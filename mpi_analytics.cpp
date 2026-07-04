// mpi_analytics.cpp
// CSC580 Group Assignment - Distributed Data Analytics Using MPI
// MPI parallel implementation of all 6 analytical tasks. Mirrors
// sequential_analytics.cpp task-for-task so results can be diffed directly.
//
// Dataset format (matches generate_data.cpp exactly):
//   [8-byte header: int64_t N]
//   [N doubles: Column A]
//   [N doubles: Column B]
//   NOT interleaved - Column A block comes entirely before Column B block.
//
// Data distribution strategy:
//   - Only rank 0 (master) reads dataset.bin from disk.
//   - N is broadcast to all ranks via MPI_Bcast.
//   - Column A and Column B are each distributed via MPI_Scatterv, using a
//     block partition (base = N/numRanks, first `remainder` ranks get one
//     extra point). Every rank computes the same counts/displs arrays
//     independently and deterministically, so no extra communication is
//     needed to agree on the partition.
//
// Task-by-task MPI approach:
//   1. Basic Statistics : local partial sums -> MPI_Reduce (SUM/MIN/MAX) ->
//                          MPI_Bcast the global mean/stddev back out (needed
//                          by later tasks).
//   2. Histogram        : each rank bins its local data against the GLOBAL
//                          min/max range, then MPI_Reduce (SUM) combines the
//                          per-rank bin counts into the global histogram.
//   3. Sorting           : each rank sorts its own chunk locally (std::sort),
//                          MPI_Gatherv brings the sorted chunks back to
//                          root, and root performs an O(N) k-way merge of
//                          the P pre-sorted chunks. This is genuinely
//                          parallel (the expensive O(n log n) sort work is
//                          split across ranks) while avoiding the added risk
//                          of a full Sample Sort implementation.
//   4. Pearson Correlation: local partial sums (using globally broadcast
//                          means) -> MPI_Reduce (SUM) -> root finalizes.
//   5. Moving Average    : with a 1,000-point window and multi-million-point
//                          chunks, the very first window lies entirely
//                          inside rank 0's chunk and the very last window
//                          lies entirely inside the last rank's chunk, so
//                          each can compute its boundary value locally with
//                          no halo exchange; the last rank sends its value
//                          to root with a single MPI_Send/MPI_Recv. The
//                          total count is a closed-form formula (N - window
//                          + 1), needing no communication at all.
//   6. Outlier Detection  : local counts (using globally broadcast mean and
//                          stddev) -> MPI_Reduce (SUM) for the count; a
//                          small fixed-size MPI_Gather collects a handful of
//                          sample global indices from each rank for
//                          spot-checking.
//
// Usage:
//   mpiexec -n <P> -hosts <hostlist> mpi_analytics.exe [dataset.bin]
//   (dataset.bin must be readable by rank 0 - i.e. present on the Master
//    laptop's working directory)
//
// Output:
//   - Rank 0 prints per-task results and timing to console
//   - Rank 0 writes results_mpi.txt in the same key:value format as
//     results_sequential.txt for direct diffing.

#include <mpi.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <string>
#include <cstdint>
#include <iomanip>
#include <queue>

// ---------------------------------------------------------------------
// Data loading (rank 0 only) - identical format handling to the
// sequential program.
// ---------------------------------------------------------------------
bool loadDataset(const std::string& path, std::vector<double>& x, std::vector<double>& y) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "ERROR: Could not open dataset file: " << path << std::endl;
        return false;
    }

    std::streamsize fileBytes = file.tellg();
    file.seekg(0, std::ios::beg);

    int64_t pointCount = 0;
    file.read(reinterpret_cast<char*>(&pointCount), sizeof(pointCount));
    if (!file || pointCount <= 0) {
        std::cerr << "ERROR: Failed to read valid 8-byte header from dataset file." << std::endl;
        return false;
    }

    std::streamsize expectedBytes = static_cast<std::streamsize>(sizeof(pointCount) +
                                     2 * static_cast<int64_t>(pointCount) * static_cast<int64_t>(sizeof(double)));
    if (expectedBytes != fileBytes) {
        std::cerr << "ERROR: Header says " << pointCount << " points (expected file size "
                  << expectedBytes << " bytes) but actual file size is "
                  << fileBytes << " bytes. File may be corrupt or truncated." << std::endl;
        return false;
    }

    size_t n = static_cast<size_t>(pointCount);
    x.resize(n);
    y.resize(n);

    file.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(n * sizeof(double)));
    if (!file) {
        std::cerr << "ERROR: Failed reading Column A block from dataset file." << std::endl;
        return false;
    }

    file.read(reinterpret_cast<char*>(y.data()), static_cast<std::streamsize>(n * sizeof(double)));
    if (!file) {
        std::cerr << "ERROR: Failed reading Column B block from dataset file." << std::endl;
        return false;
    }

    std::cout << "[Rank 0] Loaded " << n << " points (header count matches file size: OK)." << std::endl;
    return true;
}

// ---------------------------------------------------------------------
// Deterministic block partition - every rank computes the same arrays.
// ---------------------------------------------------------------------
void computePartition(int64_t N, int numRanks, std::vector<int>& counts, std::vector<int>& displs) {
    counts.assign(numRanks, 0);
    displs.assign(numRanks, 0);

    int64_t base = N / numRanks;
    int64_t remainder = N % numRanks;
    int64_t offset = 0;
    for (int r = 0; r < numRanks; ++r) {
        int64_t c = base + (r < remainder ? 1 : 0);
        counts[r] = static_cast<int>(c);
        displs[r] = static_cast<int>(offset);
        offset += c;
    }
}

// ---------------------------------------------------------------------
// Histogram (same logic as sequential program, operates on whatever data
// vector is passed in - used here on each rank's local chunk).
// ---------------------------------------------------------------------
std::vector<long long> computeHistogramLocal(const std::vector<double>& data,
                                              double minVal, double maxVal,
                                              int numBins) {
    std::vector<long long> bins(numBins, 0);
    double range = maxVal - minVal;
    if (range <= 0.0) {
        bins[0] = static_cast<long long>(data.size());
        return bins;
    }

    for (double v : data) {
        int binIndex = static_cast<int>(((v - minVal) / range) * numBins);
        if (binIndex >= numBins) binIndex = numBins - 1;
        if (binIndex < 0) binIndex = 0;
        bins[binIndex]++;
    }
    return bins;
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank = 0, numRanks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    std::string datasetPath = "dataset.bin";
    if (argc >= 2) datasetPath = argv[1];

    if (rank == 0) {
        std::cout << "=== MPI Parallel Analytics (running on " << numRanks << " ranks) ===" << std::endl;
        std::cout << "Dataset file: " << datasetPath << std::endl;
    }

    // ---- Load on rank 0, broadcast success/failure, then N ----
    std::vector<double> fullX, fullY; // only populated on rank 0
    int64_t N = 0;
    int loadOk = 0;
    double loadTime = 0.0;

    if (rank == 0) {
        double loadStart = MPI_Wtime();
        loadOk = loadDataset(datasetPath, fullX, fullY) ? 1 : 0;
        double loadEnd = MPI_Wtime();
        loadTime = loadEnd - loadStart;
        N = static_cast<int64_t>(fullX.size());
    }

    MPI_Bcast(&loadOk, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!loadOk) {
        if (rank == 0) std::cerr << "Aborting: dataset failed to load." << std::endl;
        MPI_Finalize();
        return 1;
    }

    MPI_Bcast(&N, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    // ---- Deterministic partition, computed identically on every rank ----
    std::vector<int> counts, displs;
    computePartition(N, numRanks, counts, displs);
    int localCount = counts[rank];

    const int WINDOW_SIZE = 1000;
    if (localCount < WINDOW_SIZE) {
        if (rank == 0) {
            std::cerr << "ERROR: Local chunk size (" << localCount
                      << ") is smaller than the moving-average window ("
                      << WINDOW_SIZE << "). Use fewer ranks or a larger dataset." << std::endl;
        }
        MPI_Finalize();
        return 1;
    }

    // ---- Scatter Column A and Column B ----
    std::vector<double> localX(localCount), localY(localCount);
    MPI_Scatterv(rank == 0 ? fullX.data() : nullptr, counts.data(), displs.data(), MPI_DOUBLE,
                 localX.data(), localCount, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? fullY.data() : nullptr, counts.data(), displs.data(), MPI_DOUBLE,
                 localY.data(), localCount, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    std::ofstream out;
    if (rank == 0) {
        out.open("results_mpi.txt");
        out << std::fixed << std::setprecision(6);
        out << "num_points:" << N << std::endl;
        out << "num_ranks:" << numRanks << std::endl;
        out << "load_time_sec:" << loadTime << std::endl;
    }

    // =======================================================================
    // Task 1: Basic Statistics (mean, variance, stddev, min, max) for X
    // =======================================================================
    MPI_Barrier(MPI_COMM_WORLD);
    double t1s = MPI_Wtime();

    double localSumX = 0.0, localMinX = localX[0], localMaxX = localX[0];
    for (double v : localX) {
        localSumX += v;
        if (v < localMinX) localMinX = v;
        if (v > localMaxX) localMaxX = v;
    }

    double globalSumX = 0.0, globalMinX = 0.0, globalMaxX = 0.0;
    MPI_Reduce(&localSumX, &globalSumX, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localMinX, &globalMinX, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localMaxX, &globalMaxX, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    double meanX = 0.0;
    if (rank == 0) meanX = globalSumX / static_cast<double>(N);
    MPI_Bcast(&meanX, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double localSumSqX = 0.0;
    for (double v : localX) {
        double diff = v - meanX;
        localSumSqX += diff * diff;
    }
    double globalSumSqX = 0.0;
    MPI_Reduce(&localSumSqX, &globalSumSqX, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    double varianceX = 0.0, stddevX = 0.0;
    if (rank == 0) {
        varianceX = globalSumSqX / static_cast<double>(N);
        stddevX = std::sqrt(varianceX);
    }
    MPI_Bcast(&stddevX, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    // Every rank also needs global min/max for Task 2's histogram binning.
    MPI_Bcast(&globalMinX, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&globalMaxX, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Mean of Y, needed for Task 4 (Pearson correlation).
    double localSumY = 0.0;
    for (double v : localY) localSumY += v;
    double globalSumY = 0.0;
    MPI_Reduce(&localSumY, &globalSumY, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double meanY = 0.0;
    if (rank == 0) meanY = globalSumY / static_cast<double>(N);
    MPI_Bcast(&meanY, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t1e = MPI_Wtime();

    if (rank == 0) {
        double t1 = t1e - t1s;
        std::cout << "\n[Task 1] Basic Statistics (" << t1 << " s)" << std::endl;
        std::cout << "  mean=" << meanX << " variance=" << varianceX
                  << " stddev=" << stddevX << " min=" << globalMinX
                  << " max=" << globalMaxX << std::endl;
        out << "task1_time_sec:" << t1 << std::endl;
        out << "task1_mean:" << meanX << std::endl;
        out << "task1_variance:" << varianceX << std::endl;
        out << "task1_stddev:" << stddevX << std::endl;
        out << "task1_min:" << globalMinX << std::endl;
        out << "task1_max:" << globalMaxX << std::endl;
    }

    // =======================================================================
    // Task 2: Histogram (fixed 50 bins across the global min/max range)
    // =======================================================================
    const int NUM_BINS = 50;
    MPI_Barrier(MPI_COMM_WORLD);
    double t2s = MPI_Wtime();

    std::vector<long long> localBins = computeHistogramLocal(localX, globalMinX, globalMaxX, NUM_BINS);
    std::vector<long long> globalBins(NUM_BINS, 0);
    MPI_Reduce(localBins.data(), globalBins.data(), NUM_BINS, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t2e = MPI_Wtime();

    if (rank == 0) {
        double t2 = t2e - t2s;
        std::cout << "\n[Task 2] Histogram (" << NUM_BINS << " bins, " << t2 << " s)" << std::endl;
        out << "task2_time_sec:" << t2 << std::endl;
        out << "task2_num_bins:" << NUM_BINS << std::endl;
        for (int i = 0; i < NUM_BINS; ++i) {
            out << "task2_bin_" << i << ":" << globalBins[i] << std::endl;
        }
    }

    // =======================================================================
    // Task 3: Sort - each rank sorts its own chunk, root gathers and merges
    // =======================================================================
    MPI_Barrier(MPI_COMM_WORLD);
    double t3s = MPI_Wtime();

    std::vector<double> localSorted = localX; // don't disturb localX, needed later
    std::sort(localSorted.begin(), localSorted.end());

    std::vector<double> gatheredSorted;
    if (rank == 0) gatheredSorted.resize(N);
    MPI_Gatherv(localSorted.data(), localCount, MPI_DOUBLE,
                rank == 0 ? gatheredSorted.data() : nullptr,
                counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double sortedMin = 0.0, sortedMax = 0.0;
    if (rank == 0) {
        // k-way merge of the P pre-sorted blocks [displs[r], displs[r]+counts[r])
        std::vector<double> merged(N);
        struct HeapItem { double value; int block; int indexInBlock; };
        struct Cmp { bool operator()(const HeapItem& a, const HeapItem& b) const { return a.value > b.value; } };
        std::priority_queue<HeapItem, std::vector<HeapItem>, Cmp> heap;

        for (int r = 0; r < numRanks; ++r) {
            if (counts[r] > 0) {
                heap.push({gatheredSorted[displs[r]], r, 0});
            }
        }

        for (int64_t i = 0; i < N; ++i) {
            HeapItem top = heap.top();
            heap.pop();
            merged[i] = top.value;
            int nextIndex = top.indexInBlock + 1;
            if (nextIndex < counts[top.block]) {
                heap.push({gatheredSorted[displs[top.block] + nextIndex], top.block, nextIndex});
            }
        }

        sortedMin = merged.front();
        sortedMax = merged.back();
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t3e = MPI_Wtime();

    if (rank == 0) {
        double t3 = t3e - t3s;
        std::cout << "\n[Task 3] Sort (" << t3 << " s)" << std::endl;
        std::cout << "  sorted_min=" << sortedMin << " sorted_max=" << sortedMax << std::endl;
        out << "task3_time_sec:" << t3 << std::endl;
        out << "task3_sorted_min:" << sortedMin << std::endl;
        out << "task3_sorted_max:" << sortedMax << std::endl;
    }

    // =======================================================================
    // Task 4: Pearson Correlation between X and Y
    // =======================================================================
    MPI_Barrier(MPI_COMM_WORLD);
    double t4s = MPI_Wtime();

    double localNumerator = 0.0, localSumSqXc = 0.0, localSumSqYc = 0.0;
    for (int i = 0; i < localCount; ++i) {
        double dx = localX[i] - meanX;
        double dy = localY[i] - meanY;
        localNumerator += dx * dy;
        localSumSqXc += dx * dx;
        localSumSqYc += dy * dy;
    }

    double globalNumerator = 0.0, globalSumSqXc = 0.0, globalSumSqYc = 0.0;
    MPI_Reduce(&localNumerator, &globalNumerator, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localSumSqXc, &globalSumSqXc, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localSumSqYc, &globalSumSqYc, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    double correlation = 0.0;
    if (rank == 0) {
        double denominator = std::sqrt(globalSumSqXc * globalSumSqYc);
        correlation = (denominator == 0.0) ? 0.0 : (globalNumerator / denominator);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t4e = MPI_Wtime();

    if (rank == 0) {
        double t4 = t4e - t4s;
        std::cout << "\n[Task 4] Pearson Correlation (" << t4 << " s)" << std::endl;
        std::cout << "  correlation=" << correlation << std::endl;
        out << "task4_time_sec:" << t4 << std::endl;
        out << "task4_correlation:" << correlation << std::endl;
    }

    // =======================================================================
    // Task 5: Moving Average (window = 1000)
    // First window lies entirely in rank 0's chunk; last window lies
    // entirely in the last rank's chunk (guaranteed since we checked
    // localCount >= WINDOW_SIZE for every rank above). No halo exchange
    // needed for these two boundary summary values; count is closed-form.
    // =======================================================================
    MPI_Barrier(MPI_COMM_WORLD);
    double t5s = MPI_Wtime();

    double firstValue = 0.0;
    if (rank == 0) {
        double windowSum = 0.0;
        for (int i = 0; i < WINDOW_SIZE; ++i) windowSum += localX[i];
        firstValue = windowSum / WINDOW_SIZE;
    }

    int lastRank = numRanks - 1;
    double lastValue = 0.0;
    if (rank == lastRank) {
        double windowSum = 0.0;
        for (int i = localCount - WINDOW_SIZE; i < localCount; ++i) windowSum += localX[i];
        lastValue = windowSum / WINDOW_SIZE;
        if (lastRank != 0) {
            MPI_Send(&lastValue, 1, MPI_DOUBLE, 0, /*tag*/ 100, MPI_COMM_WORLD);
        }
    }
    if (rank == 0 && lastRank != 0) {
        MPI_Recv(&lastValue, 1, MPI_DOUBLE, lastRank, /*tag*/ 100, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    int64_t maCount = N - WINDOW_SIZE + 1; // closed-form, no communication needed

    MPI_Barrier(MPI_COMM_WORLD);
    double t5e = MPI_Wtime();

    if (rank == 0) {
        double t5 = t5e - t5s;
        std::cout << "\n[Task 5] Moving Average (window=" << WINDOW_SIZE << ", " << t5 << " s)" << std::endl;
        std::cout << "  first_value=" << firstValue << " last_value=" << lastValue
                  << " count=" << maCount << std::endl;
        out << "task5_time_sec:" << t5 << std::endl;
        out << "task5_window_size:" << WINDOW_SIZE << std::endl;
        out << "task5_first_value:" << firstValue << std::endl;
        out << "task5_last_value:" << lastValue << std::endl;
        out << "task5_count:" << maCount << std::endl;
    }

    // =======================================================================
    // Task 6: Outlier Detection (|Z| > 3), using the global mean/stddev
    // already computed and broadcast in Task 1.
    // =======================================================================
    MPI_Barrier(MPI_COMM_WORLD);
    double t6s = MPI_Wtime();

    const int MAX_SAMPLES_PER_RANK = 5;
    long long localOutlierCount = 0;
    std::vector<long long> localSampleIndices; // stores GLOBAL indices
    for (int i = 0; i < localCount; ++i) {
        double z = (localX[i] - meanX) / stddevX;
        if (std::fabs(z) > 3.0) {
            localOutlierCount++;
            if (static_cast<int>(localSampleIndices.size()) < MAX_SAMPLES_PER_RANK) {
                localSampleIndices.push_back(static_cast<long long>(displs[rank] + i));
            }
        }
    }
    // Pad to fixed size so MPI_Gather (fixed-size) can be used simply.
    long long sampleBuffer[MAX_SAMPLES_PER_RANK];
    for (int i = 0; i < MAX_SAMPLES_PER_RANK; ++i) {
        sampleBuffer[i] = (i < static_cast<int>(localSampleIndices.size())) ? localSampleIndices[i] : -1;
    }

    long long globalOutlierCount = 0;
    MPI_Reduce(&localOutlierCount, &globalOutlierCount, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    std::vector<long long> gatheredSamples;
    if (rank == 0) gatheredSamples.resize(static_cast<size_t>(MAX_SAMPLES_PER_RANK) * numRanks);
    MPI_Gather(sampleBuffer, MAX_SAMPLES_PER_RANK, MPI_LONG_LONG,
               rank == 0 ? gatheredSamples.data() : nullptr,
               MAX_SAMPLES_PER_RANK, MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t6e = MPI_Wtime();

    if (rank == 0) {
        double t6 = t6e - t6s;
        std::cout << "\n[Task 6] Outlier Detection (|Z| > 3, " << t6 << " s)" << std::endl;
        std::cout << "  outlier_count=" << globalOutlierCount << " out of " << N << " points" << std::endl;
        out << "task6_time_sec:" << t6 << std::endl;
        out << "task6_outlier_count:" << globalOutlierCount << std::endl;
        out << "task6_sample_indices:";
        int written = 0;
        for (long long idx : gatheredSamples) {
            if (idx >= 0 && written < 20) {
                out << idx << ";";
                written++;
            }
        }
        out << std::endl;
    }

    // =======================================================================
    // Totals
    // =======================================================================
    if (rank == 0) {
        double totalCompute = (t1e - t1s) + (t2e - t2s) + (t3e - t3s) + (t4e - t4s) + (t5e - t5s) + (t6e - t6s);
        std::cout << "\n=== Total compute time (tasks 1-6): " << totalCompute << " s ===" << std::endl;
        std::cout << "=== Total including load time: " << (totalCompute + loadTime) << " s ===" << std::endl;
        out << "total_compute_time_sec:" << totalCompute << std::endl;
        out << "total_time_with_load_sec:" << (totalCompute + loadTime) << std::endl;
        out.close();
        std::cout << "\nResults written to results_mpi.txt" << std::endl;
    }

    MPI_Finalize();
    return 0;
}

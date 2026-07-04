// sequential_analytics.cpp
// CSC580 Group Assignment - Distributed Data Analytics Using MPI
// Sequential (single-threaded) baseline implementation of all 6 analytical tasks.
//
// Dataset format (matches generate_data.cpp exactly):
//   [8-byte header: int64_t  N]           -- number of points per column
//   [N doubles: Column A[0..N-1]]         -- uniform [0,10000]
//   [N doubles: Column B[0..N-1]]         -- B = 0.7*A + Normal(0,500)
//   NOT interleaved - Column A block comes entirely before Column B block.
//
// Usage:
//   sequential_analytics.exe [dataset.bin]
//   - dataset.bin  : path to dataset file (default: "dataset.bin")
//   Always processes the full point count declared in the file's header
//   (10,000,000 points). EXP-2 / multi-size runs are out of scope.
//
// Output:
//   - Prints per-task results and timing to console
//   - Writes results_sequential.txt with the same info in key:value form
//     for later diffing against the MPI program's output.

#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <string>
#include <cstdint>
#include <iomanip>

using Clock = std::chrono::high_resolution_clock;

static double elapsedSeconds(const Clock::time_point& start, const Clock::time_point& end) {
    return std::chrono::duration<double>(end - start).count();
}

// ---------------------------------------------------------------------
// Data loading
// ---------------------------------------------------------------------
// File format (matches generate_data.cpp exactly):
//   [8-byte header: int64_t N]
//   [N doubles: Column A]  -- read into x
//   [N doubles: Column B]  -- read into y
bool loadDataset(const std::string& path, std::vector<double>& x, std::vector<double>& y) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "ERROR: Could not open dataset file: " << path << std::endl;
        return false;
    }

    std::streamsize fileBytes = file.tellg();
    file.seekg(0, std::ios::beg);

    // --- Read 8-byte header: point count ---
    int64_t pointCount = 0;
    file.read(reinterpret_cast<char*>(&pointCount), sizeof(pointCount));
    if (!file || pointCount <= 0) {
        std::cerr << "ERROR: Failed to read valid 8-byte header from dataset file." << std::endl;
        return false;
    }

    // --- Sanity check header against actual file size ---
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

    // Column A block (all N doubles), then Column B block (all N doubles).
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

    std::cout << "Loaded " << n << " points (header count matches file size: OK)." << std::endl;
    return true;
}

// ---------------------------------------------------------------------
// Task 1: Basic Statistics
// ---------------------------------------------------------------------
struct BasicStats {
    double mean = 0.0;
    double variance = 0.0;
    double stddev = 0.0;
    double minVal = 0.0;
    double maxVal = 0.0;
};

BasicStats computeBasicStats(const std::vector<double>& data) {
    BasicStats stats;
    size_t n = data.size();
    if (n == 0) return stats;

    double sum = 0.0;
    stats.minVal = data[0];
    stats.maxVal = data[0];

    for (double v : data) {
        sum += v;
        if (v < stats.minVal) stats.minVal = v;
        if (v > stats.maxVal) stats.maxVal = v;
    }
    stats.mean = sum / static_cast<double>(n);

    double sqDiffSum = 0.0;
    for (double v : data) {
        double diff = v - stats.mean;
        sqDiffSum += diff * diff;
    }
    stats.variance = sqDiffSum / static_cast<double>(n);
    stats.stddev = std::sqrt(stats.variance);

    return stats;
}

// ---------------------------------------------------------------------
// Task 2: Histogram Generation (fixed bin count)
// ---------------------------------------------------------------------
std::vector<size_t> computeHistogram(const std::vector<double>& data,
                                      double minVal, double maxVal,
                                      int numBins) {
    std::vector<size_t> bins(numBins, 0);
    double range = maxVal - minVal;
    if (range <= 0.0) {
        bins[0] = data.size();
        return bins;
    }

    for (double v : data) {
        int binIndex = static_cast<int>(((v - minVal) / range) * numBins);
        if (binIndex >= numBins) binIndex = numBins - 1; // handle v == maxVal
        if (binIndex < 0) binIndex = 0;
        bins[binIndex]++;
    }
    return bins;
}

// ---------------------------------------------------------------------
// Task 3: Sorting (sequential reference: std::sort)
// ---------------------------------------------------------------------
std::vector<double> sortData(const std::vector<double>& data) {
    std::vector<double> sorted = data;
    std::sort(sorted.begin(), sorted.end());
    return sorted;
}

// ---------------------------------------------------------------------
// Task 4: Pearson Correlation between column X and column Y
// ---------------------------------------------------------------------
double pearsonCorrelation(const std::vector<double>& x, const std::vector<double>& y,
                           double meanX, double meanY) {
    size_t n = x.size();
    double numerator = 0.0;
    double sumSqX = 0.0;
    double sumSqY = 0.0;

    for (size_t i = 0; i < n; ++i) {
        double dx = x[i] - meanX;
        double dy = y[i] - meanY;
        numerator += dx * dy;
        sumSqX += dx * dx;
        sumSqY += dy * dy;
    }

    double denominator = std::sqrt(sumSqX * sumSqY);
    if (denominator == 0.0) return 0.0;
    return numerator / denominator;
}

// ---------------------------------------------------------------------
// Task 5: Moving Average (fixed window size)
// ---------------------------------------------------------------------
std::vector<double> movingAverage(const std::vector<double>& data, int windowSize) {
    size_t n = data.size();
    if (n == 0 || windowSize <= 0 || static_cast<size_t>(windowSize) > n) {
        return {};
    }

    std::vector<double> result(n - windowSize + 1);

    double windowSum = 0.0;
    for (int i = 0; i < windowSize; ++i) {
        windowSum += data[i];
    }
    result[0] = windowSum / windowSize;

    for (size_t i = windowSize; i < n; ++i) {
        windowSum += data[i] - data[i - windowSize];
        result[i - windowSize + 1] = windowSum / windowSize;
    }

    return result;
}

// ---------------------------------------------------------------------
// Task 6: Outlier Detection (Z-score, |Z| > 3)
// ---------------------------------------------------------------------
size_t detectOutliers(const std::vector<double>& data, double mean, double stddev,
                       std::vector<size_t>& outlierIndices, size_t maxIndicesToStore) {
    size_t count = 0;
    if (stddev == 0.0) return 0;

    for (size_t i = 0; i < data.size(); ++i) {
        double z = (data[i] - mean) / stddev;
        if (std::fabs(z) > 3.0) {
            count++;
            if (outlierIndices.size() < maxIndicesToStore) {
                outlierIndices.push_back(i);
            }
        }
    }
    return count;
}

// ---------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------
int main(int argc, char* argv[]) {
    std::string datasetPath = "dataset.bin";
    if (argc >= 2) datasetPath = argv[1];

    std::cout << "=== Sequential Analytics Baseline ===" << std::endl;
    std::cout << "Dataset file: " << datasetPath << std::endl;

    std::vector<double> x, y;
    Clock::time_point loadStart = Clock::now();
    if (!loadDataset(datasetPath, x, y)) {
        return 1;
    }
    Clock::time_point loadEnd = Clock::now();
    double loadTime = elapsedSeconds(loadStart, loadEnd);

    size_t n = x.size();
    std::ofstream out("results_sequential.txt");
    out << std::fixed << std::setprecision(6);

    out << "num_points:" << n << std::endl;
    out << "load_time_sec:" << loadTime << std::endl;

    Clock::time_point totalStart = Clock::now();

    // ---- Task 1: Basic Statistics ----
    Clock::time_point t1s = Clock::now();
    BasicStats stats = computeBasicStats(x);
    Clock::time_point t1e = Clock::now();
    double t1 = elapsedSeconds(t1s, t1e);

    std::cout << "\n[Task 1] Basic Statistics (" << t1 << " s)" << std::endl;
    std::cout << "  mean=" << stats.mean << " variance=" << stats.variance
              << " stddev=" << stats.stddev << " min=" << stats.minVal
              << " max=" << stats.maxVal << std::endl;

    out << "task1_time_sec:" << t1 << std::endl;
    out << "task1_mean:" << stats.mean << std::endl;
    out << "task1_variance:" << stats.variance << std::endl;
    out << "task1_stddev:" << stats.stddev << std::endl;
    out << "task1_min:" << stats.minVal << std::endl;
    out << "task1_max:" << stats.maxVal << std::endl;

    // ---- Task 2: Histogram ----
    const int NUM_BINS = 50;
    Clock::time_point t2s = Clock::now();
    std::vector<size_t> histogram = computeHistogram(x, stats.minVal, stats.maxVal, NUM_BINS);
    Clock::time_point t2e = Clock::now();
    double t2 = elapsedSeconds(t2s, t2e);

    std::cout << "\n[Task 2] Histogram (" << NUM_BINS << " bins, " << t2 << " s)" << std::endl;
    out << "task2_time_sec:" << t2 << std::endl;
    out << "task2_num_bins:" << NUM_BINS << std::endl;
    for (int i = 0; i < NUM_BINS; ++i) {
        out << "task2_bin_" << i << ":" << histogram[i] << std::endl;
    }

    // ---- Task 3: Sorting ----
    Clock::time_point t3s = Clock::now();
    std::vector<double> sortedX = sortData(x);
    Clock::time_point t3e = Clock::now();
    double t3 = elapsedSeconds(t3s, t3e);

    std::cout << "\n[Task 3] Sort (" << t3 << " s)" << std::endl;
    std::cout << "  sorted_min=" << sortedX.front() << " sorted_max=" << sortedX.back() << std::endl;
    out << "task3_time_sec:" << t3 << std::endl;
    out << "task3_sorted_min:" << sortedX.front() << std::endl;
    out << "task3_sorted_max:" << sortedX.back() << std::endl;

    // ---- Task 4: Pearson Correlation ----
    BasicStats statsY = computeBasicStats(y);
    Clock::time_point t4s = Clock::now();
    double correlation = pearsonCorrelation(x, y, stats.mean, statsY.mean);
    Clock::time_point t4e = Clock::now();
    double t4 = elapsedSeconds(t4s, t4e);

    std::cout << "\n[Task 4] Pearson Correlation (" << t4 << " s)" << std::endl;
    std::cout << "  correlation=" << correlation << std::endl;
    out << "task4_time_sec:" << t4 << std::endl;
    out << "task4_correlation:" << correlation << std::endl;

    // ---- Task 5: Moving Average ----
    const int WINDOW_SIZE = 1000;
    Clock::time_point t5s = Clock::now();
    std::vector<double> maResult = movingAverage(x, WINDOW_SIZE);
    Clock::time_point t5e = Clock::now();
    double t5 = elapsedSeconds(t5s, t5e);

    std::cout << "\n[Task 5] Moving Average (window=" << WINDOW_SIZE << ", " << t5 << " s)" << std::endl;
    if (!maResult.empty()) {
        std::cout << "  first_value=" << maResult.front()
                  << " last_value=" << maResult.back()
                  << " count=" << maResult.size() << std::endl;
        out << "task5_time_sec:" << t5 << std::endl;
        out << "task5_window_size:" << WINDOW_SIZE << std::endl;
        out << "task5_first_value:" << maResult.front() << std::endl;
        out << "task5_last_value:" << maResult.back() << std::endl;
        out << "task5_count:" << maResult.size() << std::endl;
    } else {
        std::cout << "  (window larger than dataset, skipped)" << std::endl;
        out << "task5_time_sec:" << t5 << std::endl;
        out << "task5_skipped:true" << std::endl;
    }

    // ---- Task 6: Outlier Detection ----
    std::vector<size_t> outlierIndices;
    const size_t MAX_INDICES_TO_STORE = 20; // store first 20 for spot-checking only
    Clock::time_point t6s = Clock::now();
    size_t outlierCount = detectOutliers(x, stats.mean, stats.stddev, outlierIndices, MAX_INDICES_TO_STORE);
    Clock::time_point t6e = Clock::now();
    double t6 = elapsedSeconds(t6s, t6e);

    std::cout << "\n[Task 6] Outlier Detection (|Z| > 3, " << t6 << " s)" << std::endl;
    std::cout << "  outlier_count=" << outlierCount << " out of " << n << " points" << std::endl;
    out << "task6_time_sec:" << t6 << std::endl;
    out << "task6_outlier_count:" << outlierCount << std::endl;
    out << "task6_sample_indices:";
    for (size_t idx : outlierIndices) out << idx << ";";
    out << std::endl;

    Clock::time_point totalEnd = Clock::now();
    double totalTime = elapsedSeconds(totalStart, totalEnd);

    std::cout << "\n=== Total compute time (tasks 1-6): " << totalTime << " s ===" << std::endl;
    std::cout << "=== Total including load time: " << (totalTime + loadTime) << " s ===" << std::endl;

    out << "total_compute_time_sec:" << totalTime << std::endl;
    out << "total_time_with_load_sec:" << (totalTime + loadTime) << std::endl;

    out.close();
    std::cout << "\nResults written to results_sequential.txt" << std::endl;

    return 0;
}

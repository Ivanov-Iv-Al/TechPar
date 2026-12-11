#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <iomanip>
#include <omp.h>
#include <sys/resource.h>

double get_peak_rss_mb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss / 1024.0; // В Linux ru_maxrss возвращается в КБ
}

static void matmul_ref(int m, int l, int n, const double *A, const double *B, double *C) {
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int p = 0; p < l; ++p)
                s += A[(size_t)i * l + p] * B[(size_t)p * n + j];
            C[(size_t)i * n + j] = s;
        }
}

// 1. Ленточное разбиение по строкам
static void matmul_row_bands(int m, int l, int n, const double *A, const double *B, double *C, int k) {
    int nbands = (m + k - 1) / k;
    #pragma omp parallel for schedule(static)
    for (int band = 0; band < nbands; ++band) {
        int i0 = band * k, i1 = std::min(i0 + k, m);
        for (int i = i0; i < i1; ++i)
            for (int j = 0; j < n; ++j) {
                double s = 0.0;
                for (int p = 0; p < l; ++p)
                    s += A[(size_t)i * l + p] * B[(size_t)p * n + j];
                C[(size_t)i * n + j] = s;
            }
    }
}

// 2. Блочное разбиение (pb x qb x rb)
static void matmul_blocks(int m, int l, int n, const double *A, const double *B, double *C, int block) {
    int MB = (m + block - 1) / block;
    int NB = (n + block - 1) / block;
    int KB = (l + block - 1) / block;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < MB * NB; ++t) {
        int bi = t / NB, bj = t % NB;
        int i0 = bi * block, i1 = std::min(i0 + block, m);
        int j0 = bj * block, j1 = std::min(j0 + block, n);
        for (int i = i0; i < i1; ++i)
            for (int j = j0; j < j1; ++j) C[(size_t)i * n + j] = 0.0;
        for (int kk = 0; kk < KB; ++kk) {
            int p0 = kk * block, p1 = std::min(p0 + block, l);
            for (int i = i0; i < i1; ++i)
                for (int p = p0; p < p1; ++p) {
                    double a = A[(size_t)i * l + p];
                    for (int j = j0; j < j1; ++j)
                        C[(size_t)i * n + j] += a * B[(size_t)p * n + j];
                }
        }
    }
}

// 3. Кэш-блочное разбиение (64x64 под L1)
static void matmul_cache_blocks(int m, int l, int n, const double *A, const double *B, double *C, int block) {
    matmul_blocks(m, l, n, A, B, C, block);
}

// 4. Кэш-блочное разбиение с построчным обходом и указателями для векторизации
static void matmul_cache_blocks_row(int m, int l, int n, const double *A, const double *B, double *C, int block) {
    int MB = (m + block - 1) / block;
    int NB = (n + block - 1) / block;
    int KB = (l + block - 1) / block;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < MB * NB; ++t) {
        int bi = t / NB, bj = t % NB;
        int i0 = bi * block, i1 = std::min(i0 + block, m);
        int j0 = bj * block, j1 = std::min(j0 + block, n);
        for (int i = i0; i < i1; ++i)
            for (int j = j0; j < j1; ++j) C[(size_t)i * n + j] = 0.0;
        for (int kk = 0; kk < KB; ++kk) {
            int p0 = kk * block, p1 = std::min(p0 + block, l);
            for (int i = i0; i < i1; ++i) {
                const double *Ai = A + (size_t)i * l;
                double *Ci = C + (size_t)i * n;
                for (int p = p0; p < p1; ++p) {
                    double a = Ai[p];
                    const double *Bp = B + (size_t)p * n;
                    for (int j = j0; j < j1; ++j)
                        Ci[j] += a * Bp[j];
                }
            }
        }
    }
}

double check_diff(int m, int n, const double *C_ref, const double *C) {
    double max_err = 0.0;
    for (size_t idx = 0; idx < (size_t)m * n; ++idx)
        max_err = std::max(max_err, std::abs(C_ref[idx] - C[idx]));
    return max_err;
}

int main(int argc, char **argv) {
    int m = (argc > 1) ? std::stoi(argv[1]) : 2000;
    int l = (argc > 2) ? std::stoi(argv[2]) : 2000;
    int n = (argc > 3) ? std::stoi(argv[3]) : 2000;
    int reps = (argc > 4) ? std::stoi(argv[4]) : 5;

    std::vector<double> A((size_t)m * l), B((size_t)l * n), C((size_t)m * n), C_ref((size_t)m * n);
    for (size_t i = 0; i < A.size(); ++i) A[i] = ((i % 97) - 48) * 0.01;
    for (size_t i = 0; i < B.size(); ++i) B[i] = ((i % 89) - 44) * 0.01;

    double t0 = omp_get_wtime();
    matmul_ref(m, l, n, A.data(), B.data(), C_ref.data());
    double t_ref = omp_get_wtime() - t0;
    std::cout << "OpenMP Ref time: " << t_ref << " s\n";

    std::ofstream csv("results_omp.csv");
    csv << "tech,scheme,threads,time_geo,rss_mb\n";

    int thread_list[] = {1, 2, 4, 8};
    const char *names[] = {"row-bands", "blocks", "cache-blocks", "cache-blocks-row"};
    int params[] = {64, 128, 64, 64};

    for (int T : thread_list) {
        omp_set_num_threads(T);
        for (int s = 0; s < 4; ++s) {
            std::vector<double> tt;
            for (int r = 0; r < reps; ++r) {
                std::fill(C.begin(), C.end(), 0.0);
                double ts = omp_get_wtime();
                if (s == 0) matmul_row_bands(m, l, n, A.data(), B.data(), C.data(), params[s]);
                else if (s == 1) matmul_blocks(m, l, n, A.data(), B.data(), C.data(), params[s]);
                else if (s == 2) matmul_cache_blocks(m, l, n, A.data(), B.data(), C.data(), params[s]);
                else matmul_cache_blocks_row(m, l, n, A.data(), B.data(), C.data(), params[s]);
                tt.push_back(omp_get_wtime() - ts);
            }
            double err = check_diff(m, n, C_ref.data(), C.data());
            if (err > 1e-9) std::cerr << "ERROR in " << names[s] << ": " << err << "\n";

            double t_geo = std::exp(std::accumulate(tt.begin(), tt.end(), 0.0,
                [](double acc, double x) { return acc + std::log(x); }) / tt.size());
            double rss = get_peak_rss_mb();

            csv << "OpenMP," << names[s] << "," << T << "," << std::fixed << std::setprecision(6)
                << t_geo << "," << rss << "\n";
            std::cout << "OMP | T=" << T << " | " << std::setw(16) << names[s]
                      << " | t=" << t_geo << " s | RSS=" << rss << " MB\n";
        }
    }
    return 0;
}

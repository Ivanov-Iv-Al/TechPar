#include <mpi.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <iomanip>
#include <sys/resource.h>

double get_peak_rss_mb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss / 1024.0;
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

// 1. MPI Ленточное разбиение по строкам (Scatterv + Bcast + Gatherv)
static void mpi_row_bands(int m, int l, int n, const double *A_full, double *B, double *C_full, int k, int rank, int size) {
    int nbands = (m + k - 1) / k;
    std::vector<int> sendcounts_A(size, 0), displs_A(size, 0);
    std::vector<int> recvcounts_C(size, 0), displs_C(size, 0);

    int offset_rows = 0;
    for (int r = 0; r < size; ++r) {
        int b0 = (nbands * r) / size;
        int b1 = (nbands * (r + 1)) / size;
        int i0 = std::min(b0 * k, m);
        int i1 = std::min(b1 * k, m);
        int rows = i1 - i0;
        sendcounts_A[r] = rows * l;
        displs_A[r] = i0 * l;
        recvcounts_C[r] = rows * n;
        displs_C[r] = i0 * n;
    }

    int local_rows = recvcounts_C[rank] / n;
    std::vector<double> A_loc((size_t)local_rows * l);
    std::vector<double> C_loc((size_t)local_rows * n, 0.0);

    MPI_Bcast(B, l * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(A_full, sendcounts_A.data(), displs_A.data(), MPI_DOUBLE,
                 A_loc.data(), sendcounts_A[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);

    for (int i = 0; i < local_rows; ++i) {
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int p = 0; p < l; ++p)
                s += A_loc[(size_t)i * l + p] * B[(size_t)p * n + j];
            C_loc[(size_t)i * n + j] = s;
        }
    }

    MPI_Gatherv(C_loc.data(), recvcounts_C[rank], MPI_DOUBLE,
                C_full, recvcounts_C.data(), displs_C.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
}

// 2 и 3. MPI Блочное и Кэш-блочное разбиение
static void mpi_blocks_generic(int m, int l, int n, double *A, double *B, double *C_full,
                               std::vector<double> &C_loc, int block, int rank, int size) {
    MPI_Bcast(A, m * l, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(B, l * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    std::fill(C_loc.begin(), C_loc.end(), 0.0);

    int MB = (m + block - 1) / block;
    int NB = (n + block - 1) / block;
    int KB = (l + block - 1) / block;
    int total_blocks = MB * NB;

    int t0 = (total_blocks * rank) / size;
    int t1 = (total_blocks * (rank + 1)) / size;

    for (int t = t0; t < t1; ++t) {
        int bi = t / NB, bj = t % NB;
        int i0 = bi * block, i1 = std::min(i0 + block, m);
        int j0 = bj * block, j1 = std::min(j0 + block, n);
        for (int kk = 0; kk < KB; ++kk) {
            int p0 = kk * block, p1 = std::min(p0 + block, l);
            for (int i = i0; i < i1; ++i)
                for (int p = p0; p < p1; ++p) {
                    double a = A[(size_t)i * l + p];
                    for (int j = j0; j < j1; ++j)
                        C_loc[(size_t)i * n + j] += a * B[(size_t)p * n + j];
                }
        }
    }

    MPI_Reduce(C_loc.data(), C_full, m * n, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
}

// 4. MPI Кэш-блочное с построчным обходом
static void mpi_cache_blocks_row(int m, int l, int n, double *A, double *B, double *C_full,
                                 std::vector<double> &C_loc, int block, int rank, int size) {
    MPI_Bcast(A, m * l, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(B, l * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    std::fill(C_loc.begin(), C_loc.end(), 0.0);

    int MB = (m + block - 1) / block;
    int NB = (n + block - 1) / block;
    int KB = (l + block - 1) / block;
    int total_blocks = MB * NB;

    int t0 = (total_blocks * rank) / size;
    int t1 = (total_blocks * (rank + 1)) / size;

    for (int t = t0; t < t1; ++t) {
        int bi = t / NB, bj = t % NB;
        int i0 = bi * block, i1 = std::min(i0 + block, m);
        int j0 = bj * block, j1 = std::min(j0 + block, n);
        for (int kk = 0; kk < KB; ++kk) {
            int p0 = kk * block, p1 = std::min(p0 + block, l);
            for (int i = i0; i < i1; ++i) {
                const double *Ai = A + (size_t)i * l;
                double *Ci = C_loc.data() + (size_t)i * n;
                for (int p = p0; p < p1; ++p) {
                    double a = Ai[p];
                    const double *Bp = B + (size_t)p * n;
                    for (int j = j0; j < j1; ++j)
                        Ci[j] += a * Bp[j];
                }
            }
        }
    }

    MPI_Reduce(C_loc.data(), C_full, m * n, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int m = (argc > 1) ? std::stoi(argv[1]) : 2000;
    int l = (argc > 2) ? std::stoi(argv[2]) : 2000;
    int n = (argc > 3) ? std::stoi(argv[3]) : 2000;
    int reps = (argc > 4) ? std::stoi(argv[4]) : 5;

    std::vector<double> A((size_t)m * l), B((size_t)l * n), C_loc((size_t)m * n);
    std::vector<double> C_full, C_ref;

    if (rank == 0) {
        C_full.resize((size_t)m * n);
        C_ref.resize((size_t)m * n);
        for (size_t i = 0; i < A.size(); ++i) A[i] = ((i % 97) - 48) * 0.01;
        for (size_t i = 0; i < B.size(); ++i) B[i] = ((i % 89) - 44) * 0.01;
        matmul_ref(m, l, n, A.data(), B.data(), C_ref.data());
    }

    const char *names[] = {"row-bands", "blocks", "cache-blocks", "cache-blocks-row"};
    int params[] = {64, 128, 64, 64};

    std::ofstream csv;
    if (rank == 0) {
        // Добавляем строки в файл (при P=1 перезаписываем с заголовком)
        csv.open("results_mpi.csv", (size == 1) ? std::ios::out : std::ios::app);
        if (size == 1) csv << "tech,scheme,threads,time_geo,rss_mb\n";
    }

    for (int s = 0; s < 4; ++s) {
        std::vector<double> tt;
        for (int r = 0; r < reps; ++r) {
            if (rank == 0) std::fill(C_full.begin(), C_full.end(), 0.0);
            MPI_Barrier(MPI_COMM_WORLD);
            double ts = MPI_Wtime();

            if (s == 0) mpi_row_bands(m, l, n, A.data(), B.data(), C_full.data(), params[s], rank, size);
            else if (s == 1 || s == 2) mpi_blocks_generic(m, l, n, A.data(), B.data(), C_full.data(), C_loc, params[s], rank, size);
            else mpi_cache_blocks_row(m, l, n, A.data(), B.data(), C_full.data(), C_loc, params[s], rank, size);

            MPI_Barrier(MPI_COMM_WORLD);
            double dt = MPI_Wtime() - ts;
            double max_dt = 0.0;
            MPI_Reduce(&dt, &max_dt, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            if (rank == 0) tt.push_back(max_dt);
        }

        double local_rss = get_peak_rss_mb();
        double total_rss = 0.0;
        MPI_Reduce(&local_rss, &total_rss, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            double max_err = 0.0;
            for (size_t idx = 0; idx < C_ref.size(); ++idx)
                max_err = std::max(max_err, std::abs(C_ref[idx] - C_full[idx]));
            if (max_err > 1e-9) std::cerr << "ERROR in MPI " << names[s] << ": " << max_err << "\n";

            double t_geo = std::exp(std::accumulate(tt.begin(), tt.end(), 0.0,
                [](double acc, double x) { return acc + std::log(x); }) / tt.size());

            csv << "MPI," << names[s] << "," << size << "," << std::fixed << std::setprecision(6)
                << t_geo << "," << total_rss << "\n";
            std::cout << "MPI | P=" << size << " | " << std::setw(16) << names[s]
                      << " | t=" << t_geo << " s | Total RSS=" << total_rss << " MB\n";
        }
    }

    MPI_Finalize();
    return 0;
}

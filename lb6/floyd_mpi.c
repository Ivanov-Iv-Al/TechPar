/*
 * Компиляция: mpicc -O2 -o floyd_mpi floyd_mpi.c
 * Запуск:     mpirun -np P ./floyd_mpi <n> <seed> [--check]
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#define INF 1000000000

static int n;
static int rows_local;      /* число строк на процессе */
static int row_start;       /* глобальный индекс первой локальной строки */
static int *A_local;        /* rows_local x n */
static int *k_row;          /* глобальная k-я строка, n */
static int *k_col;          /* глобальный k-й столбец, n */
static int *A_seq;          /* только для проверки на rank 0 */

static inline int idx(int i, int j) { return i * n + j; }

/* распределение строк: первые (n % P) процессов получают на 1 больше */
static void compute_distribution(int P, int rank)
{
    int base = n / P, rem = n % P;
    rows_local = base + (rank < rem ? 1 : 0);
    row_start = rank * base + (rank < rem ? rank : rem);
}

static void init_matrix(unsigned seed, int P)
{
    srand(seed);
    /* генерируем плотную матрицу с весами 1..100 и INF на диагонали */
    A_local = malloc(sizeof(int) * (size_t)rows_local * n);
    for (int i = 0; i < rows_local; ++i)
        for (int j = 0; j < n; ++j)
            A_local[idx(i, j)] = (i + row_start == j) ? 0 : (1 + rand() % 100);

    k_row = malloc(sizeof(int) * n);
    k_col = malloc(sizeof(int) * n);

    if (P == 1) {
        A_seq = malloc(sizeof(int) * (size_t)n * n);
        memcpy(A_seq, A_local, sizeof(int) * (size_t)n * n);
    }
}

static void floyd_mpi(int rank, int P, MPI_Comm comm)
{
    for (int k = 0; k < n; ++k) {
        int owner = -1, base = n / P, rem = n % P;
        /* ищем владельца строки k */
        for (int r = 0; r < P; ++r) {
            int cnt = base + (r < rem ? 1 : 0);
            int st = r * base + (r < rem ? r : rem);
            if (k >= st && k < st + cnt) { owner = r; break; }
        }

        if (rank == owner) {
            int li = k - row_start;
            memcpy(k_row, &A_local[idx(li, 0)], sizeof(int) * n);
            for (int j = 0; j < n; ++j) k_col[j] = A_local[idx(li, j)];

        }

        MPI_Bcast(k_row, n, MPI_INT, owner, comm);

        {
            int base_r = n / P, rem_r = n % P;
            int cnt = base_r + (rank < rem_r ? 1 : 0);
            int *sendbuf = malloc(sizeof(int) * (cnt > 0 ? cnt : 1));
            for (int i = 0; i < cnt; ++i) sendbuf[i] = A_local[idx(i, k)];
            int *recvcounts = malloc(sizeof(int) * P);
            int *displs = malloc(sizeof(int) * P);
            for (int r = 0; r < P; ++r) {
                int c = base_r + (r < rem_r ? 1 : 0);
                int st = r * base_r + (r < rem_r ? r : rem_r);
                recvcounts[r] = c; displs[r] = st;
            }
            MPI_Allgatherv(sendbuf, cnt, MPI_INT,
                           k_col, recvcounts, displs, MPI_INT, comm);
            free(sendbuf); free(recvcounts); free(displs);
        }

        for (int i = 0; i < rows_local; ++i) {
            int aik = A_local[idx(i, k)];
            if (aik == INF) continue;
            int *row = &A_local[idx(i, 0)];
            for (int j = 0; j < n; ++j) {
                int cand = aik + k_col[j];
                if (cand < row[j]) row[j] = cand;
            }
        }
    }
}

static void floyd_seq(void)
{
    for (int k = 0; k < n; ++k)
        for (int i = 0; i < n; ++i) {
            int aik = A_seq[idx(i, k)];
            if (aik == INF) continue;
            for (int j = 0; j < n; ++j) {
                int cand = aik + A_seq[idx(k, j)];
                if (cand < A_seq[idx(i, j)]) A_seq[idx(i, j)] = cand;
            }
        }
}

static int verify(int P, int rank, MPI_Comm comm)
{
    if (P != 1) {

        int *counts = malloc(sizeof(int) * P);
        int *displs = malloc(sizeof(int) * P);
        int base = n / P, rem = n % P;
        for (int r = 0; r < P; ++r) {
            int c = base + (r < rem ? 1 : 0);
            int st = r * base + (r < rem ? r : rem);
            counts[r] = c * n; displs[r] = st * n;
        }
        int *full = NULL;
        if (rank == 0) full = malloc(sizeof(int) * (size_t)n * n);
        MPI_Gatherv(A_local, rows_local * n, MPI_INT,
                    full, counts, displs, MPI_INT, 0, comm);
        int ok = 1;
        if (rank == 0) {
            int *ref = malloc(sizeof(int) * (size_t)n * n);
            /* последовательный эталон строим копией полной матрицы */
            memcpy(ref, full, sizeof(int) * (size_t)n * n);
            /* переиспользуем floyd_seq, подменив указатель */
            int *saved = A_seq; A_seq = ref; floyd_seq(); A_seq = saved;
            for (int i = 0; i < n && ok; ++i)
                for (int j = 0; j < n; ++j)
                    if (full[idx(i, j)] != ref[idx(i, j)]) { ok = 0; break; }
            free(ref); free(full);
        }
        free(counts); free(displs);
        int ok_all;
        MPI_Reduce(&ok, &ok_all, 1, MPI_INT, MPI_LAND, 0, comm);
        return (rank == 0) ? ok_all : 1;
    } else {
        int ok = 1;
        for (int i = 0; i < n * n; ++i)
            if (A_local[i] != A_seq[i]) { ok = 0; break; }
        return ok;
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    if (argc < 3) {
        if (rank == 0) fprintf(stderr, "usage: %s <n> <seed> [--check]\n", argv[0]);
        MPI_Finalize(); return 1;
    }
    n = atoi(argv[1]);
    unsigned seed = (unsigned)atoi(argv[2]);
    int do_check = (argc > 3 && strcmp(argv[3], "--check") == 0);

    compute_distribution(P, rank);
    init_matrix(seed, P);

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    floyd_mpi(rank, P, MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    double tmax;
    MPI_Reduce(&t1, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("floyd n=%d P=%d time=%.6f s\n", n, P, tmax - t0);
    }

    if (do_check) {
        int ok = verify(P, rank, MPI_COMM_WORLD);
        if (rank == 0) printf("check: %s\n", ok ? "OK" : "FAIL");
    }
    MPI_Finalize();
    return 0;
}
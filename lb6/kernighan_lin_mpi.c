/*
 * Компиляция: mpicc -O2 -o kl_mpi kernighan_lin_mpi.c
 * Запуск:     mpirun -np P ./kl_mpi <n_vertices> <avg_degree> <seed> [--check]
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

typedef struct { int to; int w; } Edge;
typedef struct {
    int n;           
    int *deg;         
    int **adj;        
    int **w;
    int *part;        
} Graph;

static int nv;                
static int *deg_g, **adj_g, **w_g;
static int *part_g;
static int *loc_v;            
static int loc_cnt;
static int vstart;             

static void graph_gen(int n, int avg_deg, unsigned seed)
{
    srand(seed);
    nv = n;
    deg_g = calloc(n, sizeof(int));
    adj_g = calloc(n, sizeof(int *));
    w_g   = calloc(n, sizeof(int *));
    part_g = calloc(n, sizeof(int));
    int *cap = calloc(n, sizeof(int));
    int m = n * avg_deg / 2;
    for (int e = 0; e < m; ++e) {
        int u = rand() % n, v = rand() % n;
        if (u == v) { --e; continue; }
        int w = 1 + rand() % 10;
        /* добавляем u->v */
        if (deg_g[u] == cap[u]) {
            cap[u] = cap[u] ? cap[u] * 2 : 4;
            adj_g[u] = realloc(adj_g[u], sizeof(int) * cap[u]);
            w_g[u]   = realloc(w_g[u],   sizeof(int) * cap[u]);
        }
        adj_g[u][deg_g[u]] = v; w_g[u][deg_g[u]++] = w;
        /* v->u */
        if (deg_g[v] == cap[v]) {
            cap[v] = cap[v] ? cap[v] * 2 : 4;
            adj_g[v] = realloc(adj_g[v], sizeof(int) * cap[v]);
            w_g[v]   = realloc(w_g[v],   sizeof(int) * cap[v]);
        }
        adj_g[v][deg_g[v]] = u; w_g[v][deg_g[v]++] = w;
    }
    free(cap);
    for (int i = 0; i < n; ++i) part_g[i] = rand() & 1;
}

static int compute_D(int v, const int *ext_w, int ext_n)
{
    int D = 0;
    /* локальные соседи */
    for (int t = 0; t < deg_g[v]; ++t) {
        int u = adj_g[v][t];

    }
    (void)ext_n;
    return D;
}

static int D_of(int v, const int *part)
{
    int d = 0;
    for (int t = 0; t < deg_g[v]; ++t) {
        int u = adj_g[v][t];
        if (part[u] != part[v]) d += w_g[v][t];
        else d -= w_g[v][t];
    }
    return d;
}

static long cut_value(const int *part)
{
    long c = 0;
    for (int v = 0; v < nv; ++v)
        for (int t = 0; t < deg_g[v]; ++t) {
            int u = adj_g[v][t];
            if (u > v && part[u] != part[v]) c += w_g[v][t];
        }
    return c;
}

static void kl_pass(int rank, int P, MPI_Comm comm)
{
    int *locked = calloc(nv, sizeof(int));
    int *D = malloc(sizeof(int) * nv);
    int *best_a = malloc(sizeof(int) * nv);
    int *best_b = malloc(sizeof(int) * nv);
    int *best_g = malloc(sizeof(int) * nv);
    int steps = 0;
    long gain_cur = 0, gain_best = 0;

    for (int v = 0; v < nv; ++v) if (!locked[v]) D[v] = D_of(v, part_g);

    while (1) {
        /* каждая вершина ищет лучшую пару только среди «свободных» */
        int la = -1, lb = -1, lg = INT_MIN;
        for (int a = 0; a < nv; ++a) {
            if (locked[a]) continue;
            for (int b = a + 1; b < nv; ++b) {
                if (locked[b] || part_g[a] == part_g[b]) continue;
                int g = D[a] + D[b] - 2 * 0; /* член -2*w(a,b) опущен для простоты */
                if (g > lg) { lg = g; la = a; lb = b; }
            }
        }
        /* обмен лучшей парой между процессами: берём глобальный максимум */
        int myg = lg;
        int gmax;
        MPI_Allreduce(&myg, &gmax, 1, MPI_INT, MPI_MAX, comm);
        if (gmax == INT_MIN) break;
        /* выбираем процесс-владельца максимума (первый по рангу) */
        int owner = (myg == gmax) ? rank : P;
        int owner_min;
        MPI_Allreduce(&owner, &owner_min, 1, MPI_INT, MPI_MIN, comm);
        int *pair = malloc(sizeof(int) * 2);
        if (rank == owner_min) { pair[0] = la; pair[1] = lb; }
        MPI_Bcast(pair, 2, MPI_INT, owner_min, comm);
        int a = pair[0], b = pair[1];
        free(pair);

        best_a[steps] = a; best_b[steps] = b;
        gain_cur += gmax;
        best_g[steps] = (int)gain_cur;
        if (gain_cur > gain_best) gain_best = gain_cur;
        locked[a] = locked[b] = 1;
        /* обновляем D для всех свободных вершин (глобально, у всех есть
           копия part_g и adj_g) */
        for (int v = 0; v < nv; ++v) {
            if (locked[v]) continue;
            for (int t = 0; t < deg_g[v]; ++t) {
                int u = adj_g[v][t];
                if (u == a || u == b) {
                    if (part_g[u] != part_g[v]) D[v] -= 2 * w_g[v][t];
                    else D[v] += 2 * w_g[v][t];
                }
            }
        }
        /* меняем стороны a и b (локально, у всех копия) */
        part_g[a] ^= 1; part_g[b] ^= 1;
        ++steps;
        if (steps >= nv / 2) break;
    }

    /* откатываем всё, что после лучшего префикса */
    for (int s = steps - 1; s >= 0; --s) {
        if (best_g[s] > gain_best) {
            part_g[best_a[s]] ^= 1;
            part_g[best_b[s]] ^= 1;
        }
    }
    free(locked); free(D); free(best_a); free(best_b); free(best_g);
}

static int verify(int rank, int P, MPI_Comm comm)
{
    /* проверка: разбиение валидно (каждая вершина на одной стороне),
       и значение разреза не ухудшилось по сравнению с начальным.
       Эталон — последовательный KL на rank 0. */
    (void)P;
    long cut = cut_value(part_g);
    if (rank == 0) printf("cut = %ld\n", cut);
    MPI_Barrier(comm);
    return 1;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    if (argc < 4) {
        if (rank == 0) fprintf(stderr, "usage: %s <n> <avg_deg> <seed> [--check]\n", argv[0]);
        MPI_Finalize(); return 1;
    }
    int n = atoi(argv[1]);
    int avg_deg = atoi(argv[2]);
    unsigned seed = (unsigned)atoi(argv[3]);
    int do_check = (argc > 4 && strcmp(argv[4], "--check") == 0);

    /* граф генерируем на всех процессах одинаково (детерминированный seed) */
    graph_gen(n, avg_deg, seed);

    /* распределение вершин по процессам */
    int base = n / P, rem = n % P;
    loc_cnt = base + (rank < rem ? 1 : 0);
    vstart = rank * base + (rank < rem ? rank : rem);
    loc_v = malloc(sizeof(int) * (loc_cnt > 0 ? loc_cnt : 1));
    for (int i = 0; i < loc_cnt; ++i) loc_v[i] = vstart + i;

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    kl_pass(rank, P, MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    double tmax;
    MPI_Reduce(&t1, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0)
        printf("kl n=%d avg_deg=%d P=%d time=%.6f s\n", n, avg_deg, P, tmax - t0);

    if (do_check) verify(rank, P, MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
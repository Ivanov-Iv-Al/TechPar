#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>
#include <stdbool.h>

void init_array(int *arr, int n, unsigned int seed) {
    srand(seed);
    for (int i = 0; i < n; i++) {
        arr[i] = rand() % 100000;
    }
}


bool is_sorted(int *arr, int n) {
    for (int i = 0; i < n - 1; i++) {
        if (arr[i] > arr[i + 1]) return false;
    }
    return true;
}

void oddEvenSort(int *arr, int n) {
    bool sorted = false;
    while (!sorted) {
        sorted = true;
        for (int i = 1; i < n - 1; i += 2) {
            if (arr[i] > arr[i + 1]) {
                int temp = arr[i];
                arr[i] = arr[i + 1];
                arr[i + 1] = temp;
                sorted = false;
            }
        }
        for (int i = 0; i < n - 1; i += 2) {
            if (arr[i] > arr[i + 1]) {
                int temp = arr[i];
                arr[i] = arr[i + 1];
                arr[i + 1] = temp;
                sorted = false;
            }
        }
    }
}

void parallelOddEvenSort(int *arr, int n) {
    bool sorted = false;
    while (!sorted) {
        int local_sorted = 1;

        #pragma omp parallel for schedule(static) reduction(&&:local_sorted)
        for (int i = 1; i < n - 1; i += 2) {
            if (arr[i] > arr[i + 1]) {
                int temp = arr[i];
                arr[i] = arr[i + 1];
                arr[i + 1] = temp;
                local_sorted = 0;
            }
        }
        
        #pragma omp parallel for schedule(static) reduction(&&:local_sorted)
        for (int i = 0; i < n - 1; i += 2) {
            if (arr[i] > arr[i + 1]) {
                int temp = arr[i];
                arr[i] = arr[i + 1];
                arr[i + 1] = temp;
                local_sorted = 0;
            }
        }
        sorted = local_sorted;
    }
}

int main() {
    int sizes[] = {10000, 20000, 30000, 40000};
    int num_sizes = 4;
    int threads[] = {1, 2, 4, 8};
    int num_threads = 4;

    printf("Size\tThreads\tTime(s)\tSorted\n");

    for (int s = 0; s < num_sizes; s++) {
        int n = sizes[s];
        int *arr = (int*)malloc(n * sizeof(int));

        for (int t = 0; t < num_threads; t++) {
            int T = threads[t];
            omp_set_num_threads(T);
            
            init_array(arr, n, 42); 
            
            double start = omp_get_wtime();
            if (T == 1) {
                oddEvenSort(arr, n); 
            } else {
                parallelOddEvenSort(arr, n);
            }
            double end = omp_get_wtime();

            printf("%d\t%d\t%f\t%s\n", n, T, end - start, is_sorted(arr, n) ? "Yes" : "No");
        }
        free(arr);
    }
    return 0;
}
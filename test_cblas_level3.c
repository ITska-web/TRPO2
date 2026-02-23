// test_cblas_level3.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "../OpenBLAS/cblas.h"

#define EPS_FLOAT 1e-4f
#define EPS_DOUBLE 1e-8

int total_tests = 0;
int passed_tests = 0;

double get_time()
{
    clock_t t = clock();
    return (double)t / CLOCKS_PER_SEC;
}

int compare_float(const float *a, const float *b, int n, float eps)
{
    for (int i = 0; i < n; i++)
    {
        if (fabsf(a[i] - b[i]) > eps)
        {
            printf("    Mismatch at [%d]: %f != %f (diff=%f)\n",
                   i, a[i], b[i], fabsf(a[i] - b[i]));
            return 0;
        }
    }
    return 1;
}

int compare_double(const double *a, const double *b, int n, double eps)
{
    for (int i = 0; i < n; i++)
    {
        if (fabs(a[i] - b[i]) > eps)
        {
            printf("    Mismatch at [%d]: %f != %f (diff=%f)\n",
                   i, a[i], b[i], fabs(a[i] - b[i]));
            return 0;
        }
    }
    return 1;
}

void test_sgemm_basic()
{
    printf("\n--- Test sgemm basic 2x2 ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_TRANSPOSE transA = CblasNoTrans;
    enum CBLAS_TRANSPOSE transB = CblasNoTrans;
    int m = 2, n = 2, k = 2;
    float alpha = 1.0f;
    float A[4] = {1, 2, 3, 4};
    float B[4] = {5, 6, 7, 8};
    float beta = 0.0f;
    float C[4] = {0};
    float expected[4] = {19, 22, 43, 50};

    cblas_sgemm(order, transA, transB, m, n, k, alpha, A, k, B, n, beta, C, n);

    total_tests++;
    if (compare_float(C, expected, 4, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_sgemm_colmajor()
{
    printf("\n--- Test sgemm column-major ---\n");
    enum CBLAS_ORDER order = CblasColMajor;
    enum CBLAS_TRANSPOSE transA = CblasNoTrans;
    enum CBLAS_TRANSPOSE transB = CblasNoTrans;
    int m = 2, n = 2, k = 2;
    float alpha = 1.0f;
    float A[4] = {1, 2, 3, 4};
    float B[4] = {5, 6, 7, 8};
    float beta = 0.0f;
    float C[4] = {0};
    float expected[4] = {23, 34, 31, 46};

    cblas_sgemm(order, transA, transB, m, n, k, alpha, A, m, B, k, beta, C, m);

    total_tests++;
    if (compare_float(C, expected, 4, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_sgemm_transpose()
{
    printf("\n--- Test sgemm with transpose ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_TRANSPOSE transA = CblasTrans;
    enum CBLAS_TRANSPOSE transB = CblasNoTrans;
    int m = 3, n = 2, k = 2;
    float alpha = 1.0f;
    float A[6] = {1, 2, 3, 4, 5, 6};
    float B[4] = {7, 8, 9, 10};
    float beta = 0.0f;
    float C[6] = {0};
    float expected[6] = {43, 48, 59, 66, 75, 84};

    cblas_sgemm(order, transA, transB, m, n, k, alpha, A, 3, B, 2, beta, C, 2);

    total_tests++;
    if (compare_float(C, expected, 6, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_sgemm_beta()
{
    printf("\n--- Test sgemm with non-zero beta ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_TRANSPOSE transA = CblasNoTrans;
    enum CBLAS_TRANSPOSE transB = CblasNoTrans;
    int m = 2, n = 2, k = 2;
    float alpha = 1.0f;
    float A[4] = {1, 2, 3, 4};
    float B[4] = {5, 6, 7, 8};
    float beta = 2.0f;
    float C[4] = {1, 1, 1, 1};
    float expected[4] = {21, 24, 45, 52};

    cblas_sgemm(order, transA, transB, m, n, k, alpha, A, k, B, n, beta, C, n);

    total_tests++;
    if (compare_float(C, expected, 4, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_sgemm_alpha_zero()
{
    printf("\n--- Test sgemm alpha = 0 ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_TRANSPOSE transA = CblasNoTrans;
    enum CBLAS_TRANSPOSE transB = CblasNoTrans;
    int m = 2, n = 2, k = 2;
    float alpha = 0.0f;
    float A[4] = {1, 2, 3, 4};
    float B[4] = {5, 6, 7, 8};
    float beta = 1.0f;
    float C[4] = {10, 20, 30, 40};
    float expected[4] = {10, 20, 30, 40};

    cblas_sgemm(order, transA, transB, m, n, k, alpha, A, k, B, n, beta, C, n);

    total_tests++;
    if (compare_float(C, expected, 4, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_sgemm_boundary()
{
    printf("\n--- Test sgemm m = 0 ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_TRANSPOSE transA = CblasNoTrans;
    enum CBLAS_TRANSPOSE transB = CblasNoTrans;
    int m = 0, n = 2, k = 2;
    float alpha = 1.0f;
    float A[4] = {1, 2, 3, 4};
    float B[4] = {5, 6, 7, 8};
    float beta = 1.0f;
    float C[4] = {10, 20, 30, 40};
    float expected[4] = {10, 20, 30, 40};

    cblas_sgemm(order, transA, transB, m, n, k, alpha, A, k, B, n, beta, C, n);

    total_tests++;
    if (compare_float(C, expected, 4, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_dgemm_basic()
{
    printf("\n--- Test dgemm basic 2x2 ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_TRANSPOSE transA = CblasNoTrans;
    enum CBLAS_TRANSPOSE transB = CblasNoTrans;
    int m = 2, n = 2, k = 2;
    double alpha = 1.0;
    double A[4] = {1, 2, 3, 4};
    double B[4] = {5, 6, 7, 8};
    double beta = 0.0;
    double C[4] = {0};
    double expected[4] = {19, 22, 43, 50};

    cblas_dgemm(order, transA, transB, m, n, k, alpha, A, k, B, n, beta, C, n);

    total_tests++;
    if (compare_double(C, expected, 4, EPS_DOUBLE))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_ssymm_left_upper()
{
    printf("\n--- Test ssymm left side, upper triangular ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_SIDE side = CblasLeft;
    enum CBLAS_UPLO uplo = CblasUpper;
    int m = 3, n = 2;
    float alpha = 1.0f;
    float A[9] = {1, 2, 3, 0, 4, 5, 0, 0, 6};
    int lda = 3;
    float B[6] = {1, 2, 3, 4, 5, 6};
    int ldb = 2;
    float beta = 0.0f;
    float C[6] = {0};
    int ldc = 2;
    float expected[6] = {22, 28, 39, 50, 48, 62};

    cblas_ssymm(order, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);

    total_tests++;
    if (compare_float(C, expected, 6, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_ssymm_right_lower()
{
    printf("\n--- Test ssymm right side, lower triangular ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_SIDE side = CblasRight;
    enum CBLAS_UPLO uplo = CblasLower;
    int m = 2, n = 3;
    float alpha = 1.0f;
    float A[9] = {1, 0, 0, 2, 4, 0, 3, 5, 6};
    int lda = 3;
    float B[6] = {1, 2, 3, 4, 5, 6};
    int ldb = 3;
    float beta = 0.0f;
    float C[6] = {0};
    int ldc = 3;
    float expected[6] = {14, 25, 31, 32, 58, 73};

    cblas_ssymm(order, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);

    total_tests++;
    if (compare_float(C, expected, 6, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_ssymm_beta()
{
    printf("\n--- Test ssymm with non-zero beta ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_SIDE side = CblasLeft;
    enum CBLAS_UPLO uplo = CblasUpper;
    int m = 2, n = 2;
    float alpha = 1.0f;
    float A[4] = {1, 2, 0, 3};
    float B[4] = {1, 2, 3, 4};
    float beta = 2.0f;
    float C[4] = {1, 1, 1, 1};
    int lda = 2, ldb = 2, ldc = 2;
    float expected[4] = {9, 12, 13, 18};

    cblas_ssymm(order, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);

    total_tests++;
    if (compare_float(C, expected, 4, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_strmm_left_upper()
{
    printf("\n--- Test strmm left, upper, no transpose ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_SIDE side = CblasLeft;
    enum CBLAS_UPLO uplo = CblasUpper;
    enum CBLAS_TRANSPOSE transA = CblasNoTrans;
    enum CBLAS_DIAG diag = CblasNonUnit;
    int m = 3, n = 2;
    float alpha = 1.0f;
    float A[9] = {2, 1, 1, 0, 3, 1, 0, 0, 4};
    int lda = 3;
    float B[6] = {1, 2, 3, 4, 5, 6};
    int ldb = 2;
    float expected[6] = {10, 14, 14, 18, 20, 24};

    cblas_strmm(order, side, uplo, transA, diag, m, n, alpha, A, lda, B, ldb);

    total_tests++;
    if (compare_float(B, expected, 6, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_strmm_left_lower_trans()
{
    printf("\n--- Test strmm left, lower, transpose ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_SIDE side = CblasLeft;
    enum CBLAS_UPLO uplo = CblasLower;
    enum CBLAS_TRANSPOSE transA = CblasTrans;
    enum CBLAS_DIAG diag = CblasNonUnit;
    int m = 3, n = 2;
    float alpha = 1.0f;
    float A[9] = {2, 0, 0, 1, 3, 0, 1, 1, 4};
    int lda = 3;
    float B[6] = {1, 2, 3, 4, 5, 6};
    int ldb = 2;
    float expected[6] = {10, 14, 14, 18, 20, 24};

    cblas_strmm(order, side, uplo, transA, diag, m, n, alpha, A, lda, B, ldb);

    total_tests++;
    if (compare_float(B, expected, 6, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_strmm_right_unit()
{
    printf("\n--- Test strmm right, upper, unit diagonal ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_SIDE side = CblasRight;
    enum CBLAS_UPLO uplo = CblasUpper;
    enum CBLAS_TRANSPOSE transA = CblasNoTrans;
    enum CBLAS_DIAG diag = CblasUnit;
    int m = 2, n = 3;
    float alpha = 1.0f;
    float A[9] = {1, 2, 3, 0, 1, 4, 0, 0, 1};
    int lda = 3;
    float B[6] = {1, 2, 3, 4, 5, 6};
    int ldb = 3;
    float expected[6] = {1, 4, 14, 4, 13, 38};

    cblas_strmm(order, side, uplo, transA, diag, m, n, alpha, A, lda, B, ldb);

    total_tests++;
    if (compare_float(B, expected, 6, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_strsm_solve()
{
    printf("\n--- Test strsm solve A*X = B ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_SIDE side = CblasLeft;
    enum CBLAS_UPLO uplo = CblasUpper;
    enum CBLAS_TRANSPOSE transA = CblasNoTrans;
    enum CBLAS_DIAG diag = CblasNonUnit;
    int m = 3, n = 2;
    float alpha = 1.0f;
    float A[9] = {2, 1, 1, 0, 3, 1, 0, 0, 4};
    int lda = 3;
    float B[6] = {10, 14, 14, 18, 20, 24};
    int ldb = 2;
    float expected[6] = {1, 2, 3, 4, 5, 6};

    cblas_strsm(order, side, uplo, transA, diag, m, n, alpha, A, lda, B, ldb);

    total_tests++;
    if (compare_float(B, expected, 6, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_ssyrk_upper_notrans()
{
    printf("\n--- Test ssyrk upper, no transpose ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_UPLO uplo = CblasUpper;
    enum CBLAS_TRANSPOSE trans = CblasNoTrans;
    int n = 3, k = 2;
    float alpha = 1.0f;
    float A[6] = {1, 2, 3, 4, 5, 6};
    int lda = 2;
    float beta = 0.0f;
    float C[9] = {0};
    int ldc = 3;
    float expected[9] = {5, 11, 17, 0, 25, 39, 0, 0, 61};

    cblas_ssyrk(order, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);

    total_tests++;
    if (compare_float(C, expected, 9, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_ssyrk_lower_trans()
{
    printf("\n--- Test ssyrk lower, transpose ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_UPLO uplo = CblasLower;
    enum CBLAS_TRANSPOSE trans = CblasTrans;
    int n = 2, k = 3;
    float alpha = 1.0f;
    float A[6] = {1, 2, 3, 4, 5, 6};
    int lda = 2;
    float beta = 0.0f;
    float C[4] = {0};
    int ldc = 2;
    float expected[4] = {35, 0, 44, 56};

    cblas_ssyrk(order, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);

    total_tests++;
    if (compare_float(C, expected, 4, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_ssyrk_beta()
{
    printf("\n--- Test ssyrk with non-zero beta ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_UPLO uplo = CblasUpper;
    enum CBLAS_TRANSPOSE trans = CblasNoTrans;
    int n = 2, k = 2;
    float alpha = 2.0f;
    float A[4] = {1, 2, 3, 4};
    int lda = 2;
    float beta = 3.0f;
    float C[4] = {1, 1, 0, 1};
    int ldc = 2;
    float expected[4] = {13, 25, 0, 53};

    cblas_ssyrk(order, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);

    total_tests++;
    if (compare_float(C, expected, 4, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_ssyr2k_upper_notrans()
{
    printf("\n--- Test ssyr2k upper, no transpose ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_UPLO uplo = CblasUpper;
    enum CBLAS_TRANSPOSE trans = CblasNoTrans;
    int n = 3, k = 2;
    float alpha = 1.0f;
    float A[6] = {1, 2, 3, 4, 5, 6};
    int lda = 2;
    float B[6] = {2, 3, 4, 5, 6, 7};
    int ldb = 2;
    float beta = 0.0f;
    float C[9] = {0};
    int ldc = 3;
    float expected[9] = {16, 32, 48, 0, 64, 96, 0, 0, 144};

    cblas_ssyr2k(order, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);

    total_tests++;
    if (compare_float(C, expected, 9, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_ssyr2k_lower_trans()
{
    printf("\n--- Test ssyr2k lower, transpose ---\n");
    enum CBLAS_ORDER order = CblasRowMajor;
    enum CBLAS_UPLO uplo = CblasLower;
    enum CBLAS_TRANSPOSE trans = CblasTrans;
    int n = 2, k = 3;
    float alpha = 1.0f;
    float A[6] = {1, 2, 3, 4, 5, 6};
    int lda = 2;
    float B[6] = {2, 3, 4, 5, 6, 7};
    int ldb = 2;
    float beta = 0.0f;
    float C[4] = {0};
    int ldc = 2;
    float expected[4] = {88, 0, 109, 136};

    cblas_ssyr2k(order, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc);

    total_tests++;
    if (compare_float(C, expected, 4, EPS_FLOAT))
    {
        printf("  PASSED\n");
        passed_tests++;
    }
    else
    {
        printf("  FAILED\n");
    }
}

void test_performance()
{
    printf("\n--- Performance test with different thread counts ---\n");
    int thread_counts[] = {1, 2, 4};
    int num_tests = sizeof(thread_counts) / sizeof(thread_counts[0]);

    for (int t = 0; t < num_tests; t++)
    {
        openblas_set_num_threads(thread_counts[t]);
        printf("  Threads = %d: ", thread_counts[t]);

        enum CBLAS_ORDER order = CblasRowMajor;
        enum CBLAS_TRANSPOSE transA = CblasNoTrans;
        enum CBLAS_TRANSPOSE transB = CblasNoTrans;
        int m = 500, n = 500, k = 500;
        float alpha = 1.0f, beta = 0.0f;

        float *A = (float *)malloc(m * k * sizeof(float));
        float *B = (float *)malloc(k * n * sizeof(float));
        float *C = (float *)malloc(m * n * sizeof(float));

        if (!A || !B || !C)
        {
            printf("Memory allocation failed!\n");
            free(A);
            free(B);
            free(C);
            return;
        }

        for (int i = 0; i < m * k; i++)
            A[i] = 1.0f;
        for (int i = 0; i < k * n; i++)
            B[i] = 1.0f;

        double start = get_time();
        cblas_sgemm(order, transA, transB, m, n, k, alpha, A, k, B, n, beta, C, n);
        double end = get_time();

        double time_spent = end - start;
        double gflops = 2.0 * m * n * k / time_spent / 1e9;

        printf("%.3f sec, %.2f GFLOPS\n", time_spent, gflops);

        free(A);
        free(B);
        free(C);
        total_tests++;
        passed_tests++;
    }
}

int main(int argc, char **argv)
{
    printf("========================================\n");
    printf("CBLAS Level 3 Comprehensive Tests\n");
    printf("========================================\n");

    int num_threads = 1;
    if (argc > 1)
        num_threads = atoi(argv[1]);
    openblas_set_num_threads(num_threads);
    printf("Using %d thread(s)\n", openblas_get_num_threads());
    printf("========================================\n");

    test_sgemm_basic();
    test_sgemm_colmajor();
    test_sgemm_transpose();
    test_sgemm_beta();
    test_sgemm_alpha_zero();
    test_sgemm_boundary();
    test_dgemm_basic();
    test_ssymm_left_upper();
    test_ssymm_right_lower();
    test_ssymm_beta();
    test_strmm_left_upper();
    test_strmm_left_lower_trans();
    test_strmm_right_unit();
    test_strsm_solve();
    test_ssyrk_upper_notrans();
    test_ssyrk_lower_trans();
    test_ssyrk_beta();
    test_ssyr2k_upper_notrans();
    test_ssyr2k_lower_trans();
    test_performance();

    printf("\n========================================\n");
    printf("FINAL RESULTS\n");
    printf("========================================\n");
    printf("Total tests: %d\n", total_tests);
    printf("Passed: %d\n", passed_tests);
    printf("Failed: %d\n", total_tests - passed_tests);
    printf("========================================\n");

    return (total_tests - passed_tests);
}
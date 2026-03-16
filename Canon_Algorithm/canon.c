#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define root 0

void inputMatrix(int n, char *name, double *matrix) {
	printf("Input Matrix %s: \n", name);

	for (int i = 0; i < n * n; i++) {
		scanf("%lf", &matrix[i]);
	}
}

void printMatrix(int n, char *nameMatrix, double *matrix) {
	int tmp, space = 0;
	for (int i = 0; i < n * n; i++) {
		tmp = snprintf(NULL, 0, "%.2lf", matrix[i]);

		if (tmp > space) {
			space = tmp;
		}
	}
	space += 2;

	printf("\nMatrix %s: \n", nameMatrix);
	for (int i = 0; i < n; i++) {
		for (int j = 0; j < n; j++) {
			printf("%*.4lf", space, matrix[i * n + j]);
		}
		printf("\n");
	}
}

void mulMatrix(int n, double *A, double *B, double *C) {
	for (int k = 0; k < n; k++) {
		for (int j = 0; j < n; j++) {
			for (int i = 0; i < n; i++) {
				C[i * n + j] += A[i * n + k] * B[k * n + j];
			}
		}
	}
}

int main(int argc, char **argv) {
	clock_t start, end, p_start, p_end;
	start = clock();

	int np, rank;
	MPI_Init(&argc, &argv);
	MPI_Comm_size(MPI_COMM_WORLD, &np);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);

	int n, sqrt_np = (int)sqrt(np);
	if (np != sqrt_np * sqrt_np) {
		if (rank == root) {
			printf("Error : sqrt(np) not a Integer number.\n");
		}
	} else {
		if (rank == root) {
			printf("Matrix Size: \n");
			scanf("%d", &n);
		}
		MPI_Bcast(&n, 1, MPI_INT, root, MPI_COMM_WORLD);

		if (n % sqrt_np != 0) {
			if (rank == root) {
				printf("ERROR: Matrix size and np not Divisible.\n");
			}
		} else {
			int mode = 0;
			double *A = malloc(n * n * sizeof(double));
			;
			double *B = malloc(n * n * sizeof(double));
			;
			if (rank == root) {
				while (mode != 1 && mode != 2) {
					printf("select mode: 1. Input Matrix\n");
					printf("             2. Random Matrix\n");
					scanf("%d", &mode);

					if (mode < 1 && mode > 2) {
						printf("Error: Mode only 1(input) or 2(random)\n");
					}
				}

				if (mode == 1) {
					inputMatrix(n, "A", A);
					inputMatrix(n, "B", B);
				} else if (mode == 2) {
					for (int i = 0; i < n; i++) {
						for (int j = 0; j < n; j++) {
							A[i * n + j] = (double)rand() / RAND_MAX;
							B[i * n + j] = (double)rand() / RAND_MAX;
						}
					}
					printMatrix(n, "A", A);
					printMatrix(n, "B", B);
				}
			}
			MPI_Bcast(A, n * n, MPI_DOUBLE, root, MPI_COMM_WORLD);
			MPI_Bcast(B, n * n, MPI_DOUBLE, root, MPI_COMM_WORLD);

			p_start = clock();

			MPI_Comm comm_cart;
			int n_local = n / sqrt_np;
			int coords[2], periods[2] = {1, 1}, dims[2] = {sqrt_np, sqrt_np};
			MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &comm_cart);
			MPI_Cart_coords(comm_cart, rank, 2, coords);

			double *A_local = malloc(n_local * n_local * sizeof(double));
			double *B_local = malloc(n_local * n_local * sizeof(double));
			double *C_local = calloc(n_local * n_local, sizeof(double));
			for (int i = 0; i < n_local; i++) {
				for (int j = 0; j < n_local; j++) {
					A_local[i * n_local + j] =
							A[(coords[0] * n_local + i) * n + (coords[1] * n_local + j)];
					B_local[i * n_local + j] =
							B[(coords[0] * n_local + i) * n + (coords[1] * n_local + j)];
				}
			}

			int left, right, up, down;
			MPI_Cart_shift(comm_cart, 1, -coords[0], &right, &left);
			MPI_Sendrecv_replace(A_local, n_local * n_local, MPI_DOUBLE, left, 1,
													 right, 1, comm_cart, MPI_STATUS_IGNORE);

			MPI_Cart_shift(comm_cart, 0, -coords[1], &down, &up);
			MPI_Sendrecv_replace(B_local, n_local * n_local, MPI_DOUBLE, up, 1, down,
													 1, comm_cart, MPI_STATUS_IGNORE);

			MPI_Cart_shift(comm_cart, 1, -1, &right, &left);
			MPI_Cart_shift(comm_cart, 0, -1, &down, &up);

			for (int step = 0; step < sqrt_np; step++) {
				mulMatrix(n_local, A_local, B_local, C_local);

				MPI_Sendrecv_replace(A_local, n_local * n_local, MPI_DOUBLE, left, 1,
														 right, 1, comm_cart, MPI_STATUS_IGNORE);
				MPI_Sendrecv_replace(B_local, n_local * n_local, MPI_DOUBLE, up, 1,
														 down, 1, comm_cart, MPI_STATUS_IGNORE);
			}

			double *C = NULL;
			double *recv_buffer = NULL;
			if (rank == root) {
				C = malloc(n * n * sizeof(double));
				recv_buffer = malloc(n * n * sizeof(double));
			}
			MPI_Gather(C_local, n_local * n_local, MPI_DOUBLE, recv_buffer,
								 n_local * n_local, MPI_DOUBLE, root, MPI_COMM_WORLD);

			p_end = clock();

			int n_local_sqrt = n_local * n_local;
			if (rank == root) {
				for (int p = 0; p < sqrt_np; p++) {
					int fs_index = p * sqrt_np;
					for (int i = 0; i < sqrt_np; i++) {
						for (int j = 0; j < n_local_sqrt; j++) {
							int f_index = (p * n_local) + (j / n_local);
							int r_index = (i * n_local) + (j % n_local);

							C[(f_index)*n + r_index] =
									recv_buffer[(fs_index + i) * n_local_sqrt + j];
						}
					}
				}
			}

			if (rank == root) {
				printMatrix(n, "C", C);
			}

			free(A_local);
			free(B_local);
			free(C_local);
			free(A);
			free(B);
			free(C);
			free(recv_buffer);
		}
	}

	MPI_Finalize();

	end = clock();
	if (rank == root) {
		double diff_t = (float)(end - start) / CLOCKS_PER_SEC;
		double diff_pt = (float)(p_end - p_start) / CLOCKS_PER_SEC;
		printf("Serial + Parallel run in %f seconds.\n", diff_t);
		printf("Paralel run %f secconds.\n", diff_pt);
	}
	return 0;
}

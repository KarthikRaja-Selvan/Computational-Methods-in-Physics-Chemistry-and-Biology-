#include <stdio.h>
#include <math.h>

#define hbar 1.05459e-34
#define m 9.109534e-31
#define e_0 1.602189e-19
#define pi 3.141593
#define L 200e-10
#define Nb 9
#define Nz 90

float det(int *l, int n, float M[Nb][Nb][Nb]); /* routine for calculating determinant	*/
float Mij(int i, int j);                       /* the function representing Mij	*/
float psi(float z, int k);                     /* the basis state */
float V(float z);                              /* the potential V(z) */

int main(void)
{
    float dE = 0.1;         /* energy step for solution search (meV) */
    float E;                /* the energy E (meV) */
    float Emax = 300;       /* upper limit of energy domain (meV) */
    float M[Nb][Nb][Nb];    /* the matrix Mij */
    int n = Nb;             /* number of basis states in expansion */
    int l = 0;              /* the level of determinant, 0<l<n */
    int i;                  /* index over rows */
    int j;                  /* index over columns */

    /* Open CSV files for the Hamiltonian matrix and determinant sweep */
    FILE *fp_mat = fopen("matrix_v2_hamiltonian_matrix.csv", "w");
    FILE *fp_det = fopen("matrix_v2_secular_determinant.csv", "w");
    if (fp_mat == NULL || fp_det == NULL) {
        perror("Error opening CSV file");
        return 1;
    }

    for (i = 0; i < n; i++) /* First set up matrix */
    {
        for (j = 0; j < n; j++)
        {
            M[l][i][j] = Mij(i, j); /* Generate each matrix element */
            fprintf(fp_mat, "%f%s", M[l][i][j], (j < n - 1) ? "," : "\n");
        }
    }
    fclose(fp_mat);

    /* Write CSV column header for the determinant sweep */
    fprintf(fp_det, "E_meV,det_M\n");

    /* Loop over energy domain, E is in meV, hence V0=>SI->meV */
    for (E = dE; E < Emax; E += dE)
    {
        for (i = 0; i < n; i++)
        {
            M[l][i][i] -= dE; /* subtract energy along diag. */
        }
        fprintf(fp_det, "%f,%e\n", E, det(&l, n, M));
    }

    /* Flush and close the determinant CSV file */
    fclose(fp_det);
    printf("Simulation complete. Data written to matrix_v2.csv\n");
    return 0;
} /* end main, function definitions below this line */

float Mij(int i, int j) /* function to calculate each matrix element */
{
    float dz;       /* the step length for integration */
    float mij = 0;  /* the matrix element */
    float z;        /* the position */
    int iz;         /* index over z values */

    dz = L / ((float)Nz); /* calculate step length */

    /* Add kinetic energy component */
    if (i == j)
        mij = (hbar / m) * hbar * ((float)j + 1) * ((float)j + 1) * pi * pi / (2 * L * L);

    /* Calculate potential integral */
    for (iz = 0; iz < Nz; iz++) /* first value of z is delta z */
    {
        z = ((float)iz) * dz; /* calculate z */
        mij += psi(z, i) * V(z) * psi(z, j) * dz;
    }
    return (mij / (1e-3 * e_0)); /* return value in meV */
}

float psi(float z, int k) /* calculates basis function */
{
    /* Note the (k+1): lowest basis state is sin(1*pi*z/L) */
    return (sqrt(2 / L) * sin((float)(k + 1) * pi * z / L));
}

float V(float z) /* returns the potential V(z) */
{
    float v;    /* the value of the potential */
    float z0;   /* the center of the parabolic well */

    z0 = L / 2;
    v = ((z - z0) / (100e-10)) * ((z - z0) / (100e-10)) * 0.1 * e_0;

    return (v);
}

/*
float det(int *l, int n, float M[Nb][Nb][Nb])
{
    int i, j, k;
    int sign = 1;
    float d = 0.0f;

    if ((n - *l) == 2) {
        return (M[*l][0][0] * M[*l][1][1] - M[*l][0][1] * M[*l][1][0]);
    }

    for (k = 0; k < (n - *l); k++) {
        for (i = 1; i < (n - *l); i++) {
            for (j = 0; j < (n - *l); j++) {
                if (j < k)
                    M[*l + 1][i - 1][j] = M[*l][i][j];
                else if (j > k)
                    M[*l + 1][i - 1][j - 1] = M[*l][i][j];
            }
        }
        (*l)++;
        d += sign * M[*l - 1][0][k] * det(l, n, M);
        (*l)--;
        sign *= -1;
    }

    return d;
}
*/


float det(int *l, int n, float M[Nb][Nb][Nb])
{
    float A[Nb][Nb];
    float d = 1.0f;
    int i, j, k;

    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            A[i][j] = M[*l][i][j];

    for (i = 0; i < n; i++) {
        int pivot = i;
        for (j = i + 1; j < n; j++) {
            if (fabsf(A[j][i]) > fabsf(A[pivot][i]))
                pivot = j;
        }
        if (fabsf(A[pivot][i]) < 1e-12f)
            return 0.0f;

        if (pivot != i) {
            for (k = i; k < n; k++) {
                float tmp = A[i][k];
                A[i][k] = A[pivot][k];
                A[pivot][k] = tmp;
            }
            d = -d;
        }

        d *= A[i][i];

        for (j = i + 1; j < n; j++) {
            float factor = A[j][i] / A[i][i];
            for (k = i + 1; k < n; k++) {
                A[j][k] -= factor * A[i][k];
            }
        }
    }

    return d;
}




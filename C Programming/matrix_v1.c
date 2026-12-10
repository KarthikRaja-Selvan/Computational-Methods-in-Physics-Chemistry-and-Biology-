#include <stdio.h>
#include <math.h>

#define hbar 1.05459e-34
#define m 9.109534e-31
#define e_0 1.602189e-19
#define pi 3.141593
#define L 300e-10
#define Nb 6        /* number of basis functions */
#define Nz 80       /* number of strips in integration */

int main(void)
{
    float det(int *l, int n, float M[Nb][Nb][Nb]); /* routine for calculating determinant */
    float Mij(int i, int j);                        /* the function representing Mij */
    float dE = 1;           /* energy step for solution search (meV) */
    float E;                /* the energy E (meV) */
    float Emax = 100;       /* upper limit of energy domain (meV) */
    float M[Nb][Nb][Nb];    /* the matrix Mij */
    int n = Nb;             /* number of basis states in expansion */
    int l = 0;              /* the level of determinant, 0<l<n */
    int i;                  /* index over rows */
    int j;                  /* index over columns */

    /* Open CSV files for the Hamiltonian matrix and determinant sweep */
    FILE *fp_det = fopen("matrix_v1_secular_determinant.csv", "w");
    FILE *fp_mat = fopen("matrix_v1_hamiltonian_matrix.csv", "w");
    if (fp_det == NULL || fp_mat == NULL) {
        perror("Error opening CSV file");
        return 1;
    }

    /* Write CSV column header for the determinant sweep */
    fprintf(fp_det, "E_meV,det_M\n");

    for (i = 0; i < n; i++) /* First set up matrix */
    {
        for (j = 0; j < n; j++)
        {
            M[l][i][j] = Mij(i, j); /* Generate each matrix element */
            fprintf(fp_mat, "%f%s", M[l][i][j], (j < n - 1) ? "," : "\n");
        }
    }
    fclose(fp_mat);

    /* Loop over energy domain, E is in meV */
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
    printf("Simulation complete. Data written to matrix_v1.csv\n");
    return 0;
} /* end main, function definitions below this line */

float Mij(int i, int j) /* function to calculate each matrix element */
{
    float psi(float z, int k); /* the basis state */
    float V(float z);          /* the potential V(z) */
    float dz;       /* the step length for integration */
    float mij = 0;  /* the matrix element */
    float z;        /* the position */
    int iz;         /* index over z values */

    dz = L / ((float)Nz); /* calculate step length */

    /* Add kinetic energy component, note the (j+1) */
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
    float lb;               /* quantum barrier width */
    float lw = 100e-10;     /* the quantum well width */
    float V0 = 100 * 1e-3 * e_0; /* max potential */
    float v;                /* the value of the potential */

    lb = (L - lw) / 2;

    if ((z < lb) || (z > (lb + lw)))
        v = V0;
    else
        v = 0;

    return (v);
}

float det(int *l, int n, float M[Nb][Nb][Nb]) /* recursive determinant routine */
{
    float d = 0;    /* running determinant sum */
    int i, j, k;    /* loop indices */
    int s = 1;      /* cofactor sign (+1 or -1) */

    if (n == 1)
        return (M[*l][0][0]);

    for (k = 0; k < n; k++) /* expand along top row (row 0) */
    {
        /* Build (n-1)x(n-1) minor matrix at recursion level (*l + 1) */
        for (i = 1; i < n; i++)
        {
            for (j = 0; j < n; j++)
            {
                if (j < k)
                    M[*l + 1][i - 1][j] = M[*l][i][j];
                else if (j > k)
                    M[*l + 1][i - 1][j - 1] = M[*l][i][j];
            }
        }
        (*l)++;
        d += s * M[*l - 1][0][k] * det(l, n - 1, M);
        (*l)--;
        s = -s;
    }
    return (d);
}

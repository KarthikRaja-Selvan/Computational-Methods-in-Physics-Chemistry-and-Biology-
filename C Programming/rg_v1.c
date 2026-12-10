#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define hbar 1.05459e-34
#define m 9.109534e-31
#define e_0 1.602189e-19
#define pi 3.141593
#define L 200e-10       /* length of z domain */
#define N 100           /* generate N random solutions */
#define Nb 4            /* number of basis functions */
#define Nz 1000         /* number of z coordinates */
#define seed 1          /* random number seed */

float Energy(float a[]);                        /* function for calculating the energy */
float Psi(float a[], float z);                  /* the full wave function */
float d2Psi(float a[], float dz, float z);      /* 2nd derivative of Psi */
float psi(float z, int k);                      /* the basis functions */
float V(float z);                               /* the potential V(z) */

int main(void)
{
    float a[Nb];        /* expansion coefficients (genes) aj */
    float E;            /* the energy E (J) */
    int iN;             /* index over N repetitions */
    int j;              /* index over columns */

    /* Open the CSV file for writing */
    FILE *fp = fopen("rg_v1.csv", "w");
    if (fp == NULL) {
        perror("Error opening file");
        return 1;
    }

    /* Write CSV column headers (solution index, basis genes a0..a3, energy in meV) */
    fprintf(fp, "solution_index,a0,a1,a2,a3,E_meV\n");

    srand(seed);        /* initialise random number sequence */

    for (iN = 0; iN < N; iN++) /* repeat N times */
    {
        for (j = 0; j < Nb; j++) /* Generate each gene randomly */
            a[j] = ((float)(rand() - RAND_MAX / 2)) / (RAND_MAX / 2);

        E = Energy(a);  /* evaluate the energy (fitness) */

        /* Write index, basis coefficients, and energy (in meV) to CSV */
        fprintf(fp, "%d,%f,%f,%f,%f,%f\n",
                iN, a[0], a[1], a[2], a[3], E / (1e-3 * e_0));
    }

    /* Flush and close the file */
    fclose(fp);
    printf("Simulation complete. Data written to rg_v1.csv\n");
    return 0;
} /* end main, function definitions below this line */

float Energy(float a[])
{
    float dz;           /* the integration step length */
    float top = 0;      /* <Psi|H|Psi> */
    float bot = 0;      /* <Psi|Psi> */
    float z;            /* the spatial coordinate */
    int iz;             /* index over z coordinates */

    dz = L / ((float)Nz);

    for (iz = 0; iz < Nz; iz++)
    {
        z = ((float)iz) * dz;
        top += Psi(a, z) * (-(hbar / (2 * m)) * hbar * d2Psi(a, dz, z)
                            + V(z) * Psi(a, z));
        bot += Psi(a, z) * Psi(a, z);
    }

    return (top / bot);
}

float Psi(float a[], float z) /* calculates the full wave function */
{
    float sum = 0;      /* temporary value of Psi */
    int j;              /* the index over the basis states */

    for (j = 0; j < Nb; j++)
    {
        sum += a[j] * psi(z, j);
    }
    return (sum);
}

float d2Psi(float a[], float dz, float z) /* calculates the 2nd derivative of Psi */
{
    return ((Psi(a, z + dz) - 2 * Psi(a, z) + Psi(a, z - dz)) / (dz * dz));
}

float psi(float z, int k) /* calculates basis function */
{
    /* Note the (k+1): lowest basis state is sin(1*pi*z/L) */
    return (sqrt(2 / L) * sin((float)(k + 1) * pi * z / L));
}

float V(float z) /* returns the potential V(z) */
{
    float v;            /* the value of the potential */
    float z0;           /* the center of the parabolic well */

    z0 = L / 2;
    v = ((z - z0) / (100e-10)) * ((z - z0) / (100e-10)) * 0.1 * e_0;

    return (v);
}

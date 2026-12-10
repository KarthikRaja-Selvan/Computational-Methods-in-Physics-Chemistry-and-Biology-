#include <stdio.h>
#include <math.h>

#define e_0 1.602189e-19
#define hbar 1.05459e-34
#define m 9.109534e-31
#define pi 3.141592

double E();
double Hprime();

int main(void)
{
    double E();             /* the energy of the jth state*/
    double Hprime();        /* the perturbation function*/
    double dz;              /* the integration step width */
    double L = 100e-10;     /* quantum well width */
    double sum;             /* the cumulative sum */
    double sum_state = 0;   /* cumulative sum over states */
    double psi_i;           /* the wave function */
    double psi_j;           /* the wave function */
    double z;               /* the spatial coordinate */
    int i = 1;              /* the state of interest */
    int j;                  /* index over states */
    int upper_state = 10;   /* highest state in summation */

    /* Open the CSV file for writing */
    FILE *fp = fopen("pert2.csv", "w");
    if (fp == NULL) {
        perror("Error opening file");
        return 1;
    }

    /* Write the CSV column headers */
    fprintf(fp, "upper_state_j,Delta_E_eV\n");

    dz = L / 100;
    for (j = 2; j <= upper_state; j++)
    {
        sum = 0; /* sum initialised for each j */
        for (z = 0; z < L; z += dz) /* loop along spatial axis */
        {
            psi_i = sqrt(2 / L) * sin(pi * i * z / L); /* psi-i */
            psi_j = sqrt(2 / L) * sin(pi * j * z / L); /* psi-j */
            sum += psi_j * Hprime(z) * psi_i * dz;     /* area of strip */
        }
        sum_state -= sum * sum / (E(L, j) - E(L, i));

        /* Write state count and cumulative energy shift (in eV) to CSV */
        fprintf(fp, "%d,%e\n", j, sum_state / e_0);
    }

    /* Flush and close the file */
    fclose(fp);
    printf("Simulation complete. Data written to pert2.csv\n");
    return 0;
}

double E(double L, int j) /* the energy of the jth level */
{
    return (hbar * hbar * pi * pi * j * j / (2 * m * L * L));
}

double Hprime(double z) /* the perturbation */
{
    return (e_0 * 50 * 1e+3 * 100 * (z - 50e-10)); /* eF(z-z0), F in S.I. */
}

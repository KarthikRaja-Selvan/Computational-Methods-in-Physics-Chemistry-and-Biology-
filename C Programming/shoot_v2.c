#include <stdio.h>
#include <math.h>

#define hbar 1.05459e-34
#define m 9.109534e-31
#define e_0 1.602189e-19

float psi_at_inf(float E); /* prototype ensures 0 is passed as float */

int main(void)
{
    float dE = 1e-3 * e_0; /* the energy increment */
    float E;               /* the energy E */
    float Y1, Y2;          /* psi(infinity,E1), psi(infinity,E2) */
    int state = 1;         /* bound-state index */

    /* Open the CSV file for writing */
    FILE *fp = fopen("shoot_v2.csv", "w");
    if (fp == NULL) {
        perror("Error opening file");
        return 1;
    }

    /* Write the CSV column headers */
    fprintf(fp, "state_index,E_meV\n");

    Y1 = psi_at_inf(0); /* evaluate first value */

    for (E = dE; E < e_0; E += dE) /* start loop at small value of energy */
    {
        Y2 = psi_at_inf(E); /* calculate next value */
        if (Y1 * Y2 < 0)
        {
            float E_meV = (fabs(Y1) * dE / (fabs(Y1) + fabs(Y2)) + E - dE) / (1e-3 * e_0);
            printf("E=%fmeV\n",E_meV);
            /* Write each interpolated eigenvalue to the CSV */
            fprintf(fp, "%d,%f\n", state++, E_meV);
        }
        Y1 = Y2;
    }

    /* Flush and close the file */
    fclose(fp);
    printf("\nSimulation complete. Data written to shoot_v2.csv\n");
    return 0;
} /* end main */

/* Function definitions below this line */

float psi_at_inf(float E)
{
    float dz = 1e-10;       /* the step length delta z */
    float psi0, psi1, psi2; /* psi(z-dz), psi(z), and psi(z+dz) */
    float z;                /* the spatial coordinate */

    psi0 = 0;
    psi1 = 1; /* set starting values */
    for (z = dz; z < 100e-10; z += dz) /* first value of z is delta z */
    {
        psi2 = (2 * m * (dz / hbar) * (dz / hbar) *
               (e_0 * (z / 100e-10) * (z / 100e-10) - E) + 2) * psi1 - psi0;
        psi0 = psi1;
        psi1 = psi2;
    }

    return (psi2);
}

#include <stdio.h>

#define hbar 1.05459e-34
#define m 9.109534e-31
#define e_0 1.602189e-19

int main(void)
{
    float dE = 1e-3 * e_0; /* the energy increment */
    float dz = 1e-10;      /* the step length delta z */
    float E;               /* the energy E */
    float psi0, psi1, psi2;/* psi(z-dz), psi(z), and psi(z+dz) */
    float z;               /* the spatial coordinate */

    /* Open the CSV file for writing */
    FILE *fp = fopen("shoot_v1.csv", "w");
    if (fp == NULL) {
        perror("Error opening file");
        return 1;
    }

    /* Write the CSV column headers */
    fprintf(fp, "E_meV,psi_infty\n");

    for (E = 0; E < e_0; E += dE)
    {
        psi0 = 0;
        psi1 = 1; /* set starting values */
        for (z = dz; z < 100e-10; z += dz) /* first value of z is delta z */
        {
            psi2 = (2 * m * (dz / hbar) * (dz / hbar) *
                   (e_0 * (z / 100e-10) * (z / 100e-10) - E) + 2) * psi1 - psi0;
            psi0 = psi1;
            psi1 = psi2;
        }
        printf("E=%fmeV psi(infty)=%f\n",E/(1e-3*e_0),psi2); /* The output */

        /* Write comma-separated values to the file */
        fprintf(fp, "%f,%f\n", E / (1e-3 * e_0), psi2);
    }

    /* Flush and close the file */
    fclose(fp);
    printf("\nSimulation complete. Data written to shoot_v1.csv\n");
    return 0;
}

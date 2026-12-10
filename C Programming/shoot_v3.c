#include <stdio.h>
#include <math.h>

#define hbar 1.05459e-34
#define m 9.109534e-31
#define e_0 1.602189e-19

float psi_at_inf(float E, int flag, FILE *fp_wf, int state, float E_meV);

int main(void)
{
    float dE = 0.01e-3 * e_0; /* the energy increment */
    float dummy;              /* dummy variable */
    float E;                  /* the energy E */
    float E_soln;             /* the solutions for the energy E */
    float Y1, Y2;             /* psi(infinity,E1), psi(infinity,E2) */
    int state = 1;            /* bound-state counter */

    /* Open CSV files for eigenvalues and wavefunctions */
    FILE *fp_eig = fopen("shoot_v3_eigenvalues.csv", "w");
    FILE *fp_wf  = fopen("shoot_v3_wavefunctions.csv", "w");
    if (fp_eig == NULL || fp_wf == NULL) {
        perror("Error opening CSV file");
        return 1;
    }

    /* Write CSV column headers */
    fprintf(fp_eig, "state_index,E_meV\n");
    fprintf(fp_wf, "state_index,E_meV,z_m,psi\n");

    Y1 = psi_at_inf(0.0f, 0, NULL, 0, 0.0f); /* evaluate first value */

    for (E = dE; E < e_0; E += dE) /* start loop at small value of energy */
    {
        Y2 = psi_at_inf(E, 0, NULL, 0, 0.0f); /* calculate next value */
        if (Y1 * Y2 < 0)
        {
            E_soln = fabs(Y1) * dE / (fabs(Y1) + fabs(Y2)) + E - dE;
            float E_meV = E_soln / (1e-3 * e_0);

            /* Save eigenvalue to eigenvalues.csv */
            fprintf(fp_eig, "%d,%f\n", state, E_meV);

            /* Save wave function to wavefunctions.csv */
            dummy = psi_at_inf(E, 1, fp_wf, state, E_meV);
            state++;
        }
        Y1 = Y2;
    }

    /* Flush and close both files */
    fclose(fp_eig);
    fclose(fp_wf);
    printf("\nSimulation complete. Data written to shoot_v3.csv\n");
    return 0;
} /* end main */

/* Function definitions below this line */

float psi_at_inf(float E, int flag, FILE *fp_wf, int state, float E_meV)
{
    float dz = 0.2e-10;     /* the step length delta z */
    float psi0, psi1, psi2; /* psi(z-dz), psi(z), and psi(z+dz) */
    float z;                /* the spatial coordinate */

    psi0 = 0;
    psi1 = 1; /* set starting values */
    if (flag && fp_wf != NULL)
        fprintf(fp_wf, "%d,%f,%e,%f\n", state, E_meV, 0.0, psi0); /* first point */

    for (z = dz; z < 60e-10; z += dz) /* first value of z is delta z */
    {
        if (flag && fp_wf != NULL)
            fprintf(fp_wf, "%d,%f,%e,%f\n", state, E_meV, z, psi1); /* save wf */
        psi2 = (2 * m * (dz / hbar) * (dz / hbar) *
               (e_0 * (z / 100e-10) * (z / 100e-10) - E) + 2) * psi1 - psi0;
        psi0 = psi1;
        psi1 = psi2;
    }

    return (psi2);
}

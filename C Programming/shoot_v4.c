#include <stdio.h>
#include <math.h>

#define hbar 1.05459e-34
#define m 9.109534e-31
#define e_0 1.602189e-19
#define epsilon_0 8.854188e-12
#define pi 3.141593

float psi_at_inf(float E, int flag, FILE *fp_wf, int state, float E_meV);
float V(float r);

int main(void)
{
    float dE = 1e-3 * e_0; /* the energy increment */
    float dummy;           /* dummy variable */
    float E;               /* the energy E */
    float E_soln;          /* the solutions for the energy E */
    float Y1, Y2;          /* psi(infinity,E1), psi(infinity,E2) */
    int state = 1;         /* principal quantum number n = 1, 2, ... */

    /* Open CSV files for eigenvalues and radial wavefunctions */
    FILE *fp_eig = fopen("shoot_v4_eigenvalues.csv", "w");
    FILE *fp_wf  = fopen("shoot_v4_wavefunctions.csv", "w");
    if (fp_eig == NULL || fp_wf == NULL) {
        perror("Error opening CSV file");
        return 1;
    }

    /* Write CSV column headers */
    fprintf(fp_eig, "state_index,E_meV\n");
    fprintf(fp_wf, "state_index,E_meV,r_m,R\n");

    Y1 = psi_at_inf(-20 * e_0, 0, NULL, 0, 0.0f); /* evaluate first value */

    for (E = -20 * e_0 + dE; E < 0; E += dE) /* start loop at small value of energy */
    {
        Y2 = psi_at_inf(E, 0, NULL, 0, 0.0f); /* calculate next value */
        if (Y1 * Y2 < 0)
        {
            E_soln = fabs(Y1) * dE / (fabs(Y1) + fabs(Y2)) + E - dE;
            float E_meV = E_soln / (1e-3 * e_0);

            /* Save eigenvalue to eigenvalues.csv */
            fprintf(fp_eig, "%d,%f\n", state, E_meV);

            /* Save radial wavefunction to wavefunctions.csv */
            dummy = psi_at_inf(E, 1, fp_wf, state, E_meV);
            state++;
        }
        Y1 = Y2;
    }

    /* Flush and close both files */
    fclose(fp_eig);
    fclose(fp_wf);
    printf("\nSimulation complete. Data written to shoot_v4.csv\n");
    return 0;
} /* end main */

/* Function definitions below this line */

float psi_at_inf(float E, int flag, FILE *fp_wf, int state, float E_meV)
{
    float dr = 0.001e-10;   /* the step length delta r */
    float psi0, psi1, psi2; /* R(r-dr), R(r), and R(r+dr) */
    float r;                /* the radial coordinate */

    psi0 = 1;
    psi1 = 1; /* set starting values */
    if (flag && fp_wf != NULL)
        fprintf(fp_wf, "%d,%f,%e,%f\n", state, E_meV, 0.0, psi0); /* first point */

    for (r = dr; r < 10e-10; r += dr) /* first value of r is delta r */
    {
        if (flag && fp_wf != NULL)
            fprintf(fp_wf, "%d,%f,%e,%f\n", state, E_meV, r, psi1); /* save wf */
        psi2 = (r * (2 * m * (dr / hbar) * (dr / hbar) * (V(r) - E) + 2) * psi1 + (-r + dr) * psi0) /
               (r + dr);
        psi0 = psi1;
        psi1 = psi2;
    }

    return (psi2);
}

float V(float r)
{
    return (-e_0 * e_0 / (4 * pi * epsilon_0 * r));
}

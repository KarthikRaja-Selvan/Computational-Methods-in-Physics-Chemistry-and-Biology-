#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define alpha 1         /* proportionality constant */
#define N 12            /* number of atoms */
#define L 10            /* size of system, in Angstrom */
#define r0 2            /* equilibrium separation, in A */
#define seed 1          /* random number sequence seed */

double Fij(double rij);

int main(void)
{
    double dx;          /* movement of atom i along x */
    double dy;          /* movement of atom i along y */
    double Fxi;         /* x-force on atom i */
    double Fyi;         /* y-force on atom i */
    double rij;         /* distance between atom i and j */
    double x[N];        /* x-coordinates of atoms, in A */
    double y[N];        /* y-coordinates of atoms, in A */
    int I;              /* index over Iterations */
    int i;              /* index over atoms */
    int j;              /* index over all other atoms */

    /* Open CSV files for the force curve and consolidated atomic trajectories */
    FILE *fp_force = fopen("md_force_curve.csv", "w");
    FILE *fp_traj  = fopen("md_trajectories.csv", "w");
    if (fp_force == NULL || fp_traj == NULL) {
        perror("Error opening CSV file");
        return 1;
    }

    srand(seed);        /* initialise random number sequence */

    /* Save Fij(r) curve to force_curve.csv */
    fprintf(fp_force, "rij_A,Fij\n");
    for (rij = 0.1; rij < (4 * r0); rij += 0.1)
        fprintf(fp_force, "%le,%le\n", rij, Fij(rij));
    fclose(fp_force);

    /* Write header and initial t=0 positions (iteration 0) to trajectories.csv */
    fprintf(fp_traj, "iteration,atom_id,x_A,y_A\n");
    for (i = 0; i < N; i++)
    {
        x[i] = L * (float)rand() / RAND_MAX; /* generate initial */
        y[i] = L * (float)rand() / RAND_MAX; /* atomic positions */
        fprintf(fp_traj, "0,%d,%le,%le\n", i, x[i], y[i]);
    }

    /* Relax atomic positions and append each iteration to trajectories.csv */
    for (I = 1; I < 1000; I++) /* repeat many times */
    {
        /* Log fixed anchor atom (i = 0) so every iteration has all N atoms */
        fprintf(fp_traj, "%d,0,%le,%le\n", I, x[0], y[0]);

        for (i = 1; i < N; i++) /* i=1 implies i=0 atom fixed */
        {
            Fxi = 0;
            Fyi = 0; /* reset cumulative sums */
            for (j = 0; j < N; j++)
            {
                if (j != i)
                {
                    rij = sqrt((x[j] - x[i]) * (x[j] - x[i]) +
                               (y[j] - y[i]) * (y[j] - y[i]));
                    Fxi += Fij(rij) * (x[j] - x[i]) / rij;
                    Fyi += Fij(rij) * (y[j] - y[i]) / rij;
                }
            }
            dx = alpha * Fxi / Fij(2 * r0); /* allow coordinates to alter */
            dy = alpha * Fyi / Fij(2 * r0); /* in proportion to force */
            if (dx < (-L / 100.0)) dx = -L / 100.0;
            if (dx > (L / 100.0))  dx =  L / 100.0;
            if (dy < (-L / 100.0)) dy = -L / 100.0;
            if (dy > (L / 100.0))  dy =  L / 100.0;
            x[i] += dx; /* move atom */
            y[i] += dy; /* move atom */
            fprintf(fp_traj, "%d,%d,%le,%le\n", I, i, x[i], y[i]);
        }
    }

    fclose(fp_traj);
    printf("Simulation complete. Data written to md.csv\n");
    return 0;
} /* end main */

/* Function definitions below this line */

double Fij(double rij) /* The interatomic force definition */
{
    double A = 1;   /* coefficient of attractive term */
    double B;       /* coefficient of repulsive term */
    int n = 8;      /* index of repulsive potential term */
    int m = 1;      /* index of attractive potential term */

    B = m * A * pow(r0, -m + n) / n; /* calculate B from defined r0 */

    return (-m * A * pow(rij, -m - 1) + n * B * pow(rij, -n - 1));
}

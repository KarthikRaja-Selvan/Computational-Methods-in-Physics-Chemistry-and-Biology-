#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define hbar 1.05459e-34
#define m 9.109534e-31
#define e_0 1.602189e-19
#define pi 3.141593
#define L 200e-10       /* length of z domain */
#define BIG 1           /* large energy, useful initial conditn */
#define N 100           /* number of genomes in a generation */
#define Nb 6            /* number of basis functions */
#define Ng 4            /* number of generations */
#define Nr 10           /* number allowed to reproduce (Nr<N) */
#define Nz 1000         /* number of z coordinates */
#define seed 1          /* random number seed */

typedef struct {        /* define a structure to hold both the */
    float a[Nb];        /* coefficients aj and the corresponding */
    float E;            /* fitness (energy) */
} genome;

float Energy(float a[]);                            /* function for calculating the energy	*/
genome mate(genome mother, genome father);          /* mates to genomes to produce child	*/
void order(genome any, genome fittest[]);           /* arrange fittest[Nr] genomes in order	*/
void printgenome(FILE *fp, int gen, genome any);    /* prints a genome to screen */
float Psi(float a[], float z);                      /* the full wave function */
float d2Psi(float a[], float dz, float z);          /* 2nd derivative of Psi */
float psi(float z, int k);                          /* the basis functions	*/
float V(float z);                                   /* returns the potential V(z)	*/

int main(void)
{
    genome any;         /* ANY old genome */
    genome child[N];    /* children genomes */
    genome fittest[Nr]; /* the genomes that will reproduce */
    int ic;             /* index over children */
    int ig;             /* index over generations */
    int iN;             /* index over N genomes */
    int ir;             /* index over Nr fittest genomes */
    int j;              /* index over columns */

    /* Open the CSV file for writing */
    FILE *fp = fopen("ga.csv", "w");
    if (fp == NULL) {
        perror("Error opening file");
        return 1;
    }

    /* Write CSV column headers dynamically for any Nb */
    fprintf(fp, "generation,E_meV");
    for (j = 0; j < Nb; j++)
        fprintf(fp, ",a%d", j);
    fprintf(fp, "\n");

    srand(seed);        /* initialise random number sequence */

    for (ir = 0; ir < Nr; ir++) /* initialise fittest as very unfit */
        fittest[ir].E = BIG;

    for (iN = 0; iN < N; iN++) /* generate N initial genomes randomly */
    {
        for (j = 0; j < Nb; j++) /* Generate each gene randomly */
            any.a[j] = ((float)(rand() - RAND_MAX / 2)) / (RAND_MAX / 2);

        any.E = Energy(any.a);   /* evaluate the energy (fitness) */
        order(any, fittest);     /* keep cumulative record of Nr fittest */
    } /* end for iN */

    printgenome(fp, 0, fittest[0]); /* save initial generation (gen 0) fittest genome */

    for (ig = 0; ig < Ng; ig++) /* repeat for Ng generations */
    {
        iN = 0; /* set counter for children to zero */
        for (ir = 0; ir < (Nr / 2); ir++) /* mate half with other half */
        {
            for (ic = 0; ic < (2 * N / Nr); ic++)
            {
                child[iN] = mate(fittest[ir], fittest[Nr - ir - 1]); /* monogamy */
                child[iN].E = Energy(child[iN].a); /* evaluate fitness */
                iN++; /* increment counter for children */
            }
        }
        for (iN = 0; iN < N; iN++)
            order(child[iN], fittest);

        printgenome(fp, ig + 1, fittest[0]); /* save fittest genome of generation ig+1 */
    }

    /* Flush and close the file */
    fclose(fp);
    printf("Simulation complete. Data written to ga.csv\n");
    return 0;
} /* end main, function definitions below this line */

genome mate(genome mother, genome father) /* combines two genomes to produce a child */
{
    genome child;
    int j; /* index over genes */

    for (j = 0; j < Nb; j++) /* consider each gene in turn */
    {
        if (((float)rand() / RAND_MAX) < 0.5)
            child.a[j] = mother.a[j];
        else
            child.a[j] = father.a[j];
    }

    return (child);
}

void printgenome(FILE *fp, int gen, genome any)
{
    int j; /* index over genes */

    fprintf(fp, "%d,%f", gen, any.E / (1e-3 * e_0)); /* generation & energy (meV) */
    for (j = 0; j < Nb; j++)
        fprintf(fp, ",%f", any.a[j]); /* comma-separated genes */
    fprintf(fp, "\n"); /* end line */
}

void order(genome any, genome fittest[]) /* orders fittest genomes */
{
    int ir; /* index over Nr fittest genomes */
    int iR; /* index over Nr fittest genomes */

    for (ir = 0; ir < Nr; ir++) /* compare with the Nr fittest */
    {
        if (any.E < fittest[ir].E) /* if fitter than any in list */
        {
            for (iR = Nr - 2; iR >= ir; iR--) /* consider all those higher */
            {
                fittest[iR + 1] = fittest[iR]; /* and move them up */
            }
            fittest[ir] = any; /* insert new fit genome */
            any.E = BIG; /* make BIG to avoid repeated insertion */
        }
    } /* end for ir */
}

float Energy(float a[])
{
    float dz;       /* the integration step length */
    float top = 0;  /* <Psi|H|Psi> */
    float bot = 0;  /* <Psi|Psi> */
    float z;        /* the spatial coordinate */
    int iz;         /* index over z coordinates */

    dz = L / ((float)Nz);

    for (iz = 0; iz < Nz; iz++)
    {
        z = ((float)iz) * dz;
        top += Psi(a, z) * (-(hbar / (2 * m)) * hbar * d2Psi(a, dz, z) + V(z) * Psi(a, z));
        bot += Psi(a, z) * Psi(a, z);
    }

    return (top / bot);
}

float Psi(float a[], float z) /* calculates the full wave function */
{
    float sum = 0; /* temporary value of Psi */
    int j;         /* the index over the basis states */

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
    float v;  /* the value of the potential */
    float z0; /* the center of the parabolic well */

    z0 = L / 2;
    v = ((z - z0) / (100e-10)) * ((z - z0) / (100e-10)) * 0.1 * e_0;

    return (v);
}

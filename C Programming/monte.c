#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define dt 1        /* time interval Delta t, in ps */
#define N 100       /* number of electrons */
#define T1 30       /* channel 1 lifetime, in ps */
#define T2 60       /* channel 2 lifetime, in ps */
#define seed 1      /* random number sequence seed */

int main(void)
{
    float P1, P2;   /* the scattering probabilities */
    float r;        /* a randomly generated number */
    float t = 0;    /* the time */
    int ni = N;     /* number electrons in i at t=0 */
    int nf = 0;     /* number electrons in f at t=0 */
    int ng = 0;     /* number electrons in g at t=0 */
    int i;          /* index over electrons */

    /* Open the CSV file for writing */
    FILE *fp = fopen("monte.csv", "w");
    if (fp == NULL) {
        perror("Error opening file");
        return 1;
    }

    /* Write CSV column headers and initial t = 0 populations */
    fprintf(fp, "t_ps,ni,nf,ng\n");
    fprintf(fp, "%f,%d,%d,%d\n", t, ni, nf, ng);

    P1 = (float)dt / T1;
    P2 = (float)dt / T2; /* calc. probabilities */

    srand(seed); /* initialise random number sequence */

    do
    {
        t += dt;
        for (i = 0; i < ni; i++)
        {
            r = (float)rand() / RAND_MAX; /* generate random number */
            if (r < P1) {
                ni--;
                nf++;
            } /* scattering channel 1? */
            if ((r > P1) && (r < (P1 + P2))) {
                ni--;
                ng++;
            } /* channel 2? */
        }
        /* Write comma-separated time and state populations to CSV */
        fprintf(fp, "%f,%d,%d,%d\n", t, ni, nf, ng);
    } while (ni > 0);

    /* Flush and close the file */
    fclose(fp);
    printf("Simulation complete. Data written to monte.csv\n");
    return 0;
} /* end main */

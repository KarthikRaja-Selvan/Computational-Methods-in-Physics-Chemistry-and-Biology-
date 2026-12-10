#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define seed 1 /* random number sequence seed */

int main(void)
{
    float r; /* the random number */
    int i;   /* the loop index */

    /* Open the CSV file for writing */
    FILE *fp = fopen("rand.csv", "w");
    if (fp == NULL) {
        perror("Error opening file");
        return 1;
    }

    /* Write the CSV column headers */
    fprintf(fp, "index,random_value\n");

    srand(seed); /* initialise random number sequence */

    for (i = 0; i < 1000; i++)
    {
        r = (float)rand() / RAND_MAX; /* create random number */
        /* Write comma-separated index and random value to CSV */
        fprintf(fp, "%d,%f\n", i, r);
    }

    /* Flush and close the file */
    fclose(fp);
    printf("Simulation complete. Data written to rand.csv\n");
    return 0;
} /* end main */

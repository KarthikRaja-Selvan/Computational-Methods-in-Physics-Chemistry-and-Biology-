#include <stdio.h>
#include <math.h>

#define hbar 1.05459e-34
#define m 9.109534e-31
#define e_0 1.602189e-19
#define epsilon_0 8.854188e-12
#define pi 3.141593

int main(void)
{
    double D;              /* the denominator: Etrial=N/D */
    double dr = 0.01e-10;  /* the integration strip width */
    double Etrial;         /* the expectation value <psi|H|psi> */
    double lambda;         /* the variational parameter */
    double N;              /* the numerator: Etrial=N/D */
    double r;              /* radial position of electron */

    /* Open the CSV file for writing */
    FILE *fp = fopen("var.csv", "w");
    if (fp == NULL) {
        perror("Error opening file");
        return 1;
    }

    /* Write the CSV column headers */
    fprintf(fp, "lambda_Angstrom,Etrial_eV\n");

    for (lambda = 0.01e-10; lambda < 5e-10; lambda += 0.01e-10)
    { /* vary lambda */
        N = 0;
        D = 0; /* initialise for numerical integration */
        for (r = dr; r < 10e-10; r += dr)
        {
            N += (-(hbar / (2 * m)) * hbar * (-2 / (lambda * r) + 1 / (lambda * lambda))
                  - e_0 * e_0 / (4 * pi * epsilon_0 * r)) * exp(-2 * r / lambda) * r * r;
            D += exp(-2 * r / lambda) * r * r;
        }
        N *= 4 * pi * dr;
        D *= 4 * pi * dr;
        Etrial = N / D;

        /* Write lambda (in Angstroms) and Etrial (in eV) to CSV */
        fprintf(fp, "%f,%f\n", lambda / (1e-10), Etrial / e_0);
    }

    /* Flush and close the file */
    fclose(fp);
    printf("Simulation complete. Data written to var.csv\n");
    return 0;
} /* end main */

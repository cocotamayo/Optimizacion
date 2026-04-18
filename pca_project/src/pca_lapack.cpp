#include "pca_lapack.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <lapacke.h> // Necesario para llamar a LAPACKE_dsyev

PCA::PCA(int num_components) : num_components(num_components) {}

std::vector<std::vector<double>> PCA::fit_transform(const std::vector<std::vector<double>>& data) {
    if (data.empty() || data[0].empty()) {
        return {};
    }

    int m = data.size();       // Número de filas (muestras)
    int n = data[0].size();    // Número de columnas (características)

    // Seguridad: no podemos extraer más componentes que el número original de características
    int k_components = (num_components > n) ? n : num_components;

    // 1. Calcular la media de cada característica (columna)
    std::vector<double> means(n, 0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            means[j] += data[i][j];
        }
    }
    for (int j = 0; j < n; ++j) {
        means[j] /= m;
    }

    // 2. Centrar los datos (restar la media a cada elemento)
    std::vector<std::vector<double>> centered_data = data;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            centered_data[i][j] -= means[j];
        }
    }

    // 3. Calcular la matriz de covarianza (n x n)
    // Se aplanará en un std::vector 1D para que LAPACK la entienda (formato Row-Major)
    std::vector<double> cov(n * n, 0.0);
    for (int j1 = 0; j1 < n; ++j1) {
        for (int j2 = 0; j2 < n; ++j2) {
            double sum = 0.0;
            for (int i = 0; i < m; ++i) {
                sum += centered_data[i][j1] * centered_data[i][j2];
            }
            // Fórmula de covarianza muestral: se divide entre (m - 1)
            cov[j1 * n + j2] = sum / (m - 1);
        }
    }

    // 4. Calcular Autovalores y Autovectores usando LAPACK
    std::vector<double> eigenvalues(n);
    // 'V' indica que calcule los autovectores (los guardará sobreescribiendo 'cov')
    // 'U' indica que use la parte triangular superior de la matriz simétrica
    int info = LAPACKE_dsyev(LAPACK_ROW_MAJOR, 'V', 'U', n, cov.data(), n, eigenvalues.data());

    if (info > 0) {
        std::cerr << "Error: El cálculo de LAPACK falló. info = " << info << std::endl;
        return {};
    }

    // LAPACK devuelve los autovalores ordenados de forma ASCENDENTE.
    // Los autovectores correspondientes están en las columnas de la matriz 'cov'.
    // Para PCA, necesitamos los valores más grandes, es decir, leerlos de atrás hacia adelante (DESCENDENTE).

    // Extraer los autovectores más importantes (las últimas 'k' columnas de 'cov')
    std::vector<std::vector<double>> eigenvectors(n, std::vector<double>(k_components));
    for (int i = 0; i < n; ++i) { // i = fila del autovector
        for (int j = 0; j < k_components; ++j) { // j = columna seleccionada
            // El autovalor más grande está en la columna n-1, el siguiente en n-2, etc.
            int col_index = (n - 1) - j; 
            eigenvectors[i][j] = cov[i * n + col_index];
        }
    }

    // 5. Proyectar los datos centrados en el nuevo espacio de dimensiones
    // X_pca = X_centered * Eigenvectors
    std::vector<std::vector<double>> transformed_data(m, std::vector<double>(k_components, 0.0));
    
    for (int i = 0; i < m; ++i) { // Muestras
        for (int j = 0; j < k_components; ++j) { // Componentes principales
            for (int l = 0; l < n; ++l) { // Características originales
                transformed_data[i][j] += centered_data[i][l] * eigenvectors[l][j];
            }
        }
    }

    return transformed_data;
}
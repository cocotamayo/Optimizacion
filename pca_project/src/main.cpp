#include <iostream>
#include <string>
#include <vector>
#include "pca_lapack.h"
#include "read_csv.h"
#include "write_csv.h" // Asumiendo que este es el nombre de tu header

int main() {
    std::string input_file = "../data/wine.csv";
    std::string output_file = "../data/output.csv";

    int num_components;
    std::cout << "Ingrese el número de componentes principales a conservar: ";
    std::cin >> num_components;

    // 1. Leer los datos usando tu CSVReader
    std::cout << "Leyendo datos de " << input_file << "..." << std::endl;
    CSVReader reader;
    std::vector<int> labels; // Tu función read() requiere este vector por referencia
    std::vector<std::vector<double>> data;

    try {
        // Lee el archivo y extrae las etiquetas (1ra columna) en 'labels'
        data = reader.read(input_file, labels);
    } catch (const std::exception& e) {
        std::cerr << "Error al leer el archivo: " << e.what() << std::endl;
        return 1;
    }

    if (data.empty()) {
        std::cerr << "Error: El archivo está vacío o no contiene datos válidos." << std::endl;
        return 1;
    }

    // 2. Instanciar y ejecutar PCA
    std::cout << "Ejecutando PCA..." << std::endl;
    PCA pca(num_components);
    
    // data ya NO tiene la columna de etiquetas (tu reader la borró), 
    // así que PCA se calculará solo sobre las características numéricas.
    std::vector<std::vector<double>> transformed_data = pca.fit_transform(data);

    // 3. Guardar el archivo usando tu CSVWriter
    std::cout << "Guardando resultados..." << std::endl;
    CSVWriter writer;

    // Generar encabezados dinámicos para el archivo de salida (Ej: "PC1", "PC2", ...)
    std::vector<std::string> headers;
    for (int i = 1; i <= num_components; ++i) {
        headers.push_back("PC" + std::to_string(i));
    }

    // Escribir los datos transformados
    // Nota: Aquí se guardan solo las componentes, sin las etiquetas.
    writer.write(output_file, transformed_data, headers);

    std::cout << "Datos reducidos guardados exitosamente en " << output_file << std::endl;
    
    return 0;
}
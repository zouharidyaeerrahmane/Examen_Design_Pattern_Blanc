package neuralnetwork.model;

import java.util.Objects;

public final class TrainingData {
    private final double[][] inputs;
    private final double[][] expectedOutputs;

    public TrainingData(double[][] inputs, double[][] expectedOutputs) {
        this.inputs = validatedCopy(inputs, "inputs");
        this.expectedOutputs = validatedCopy(expectedOutputs, "expected outputs");
        if (inputs.length != expectedOutputs.length) {
            throw new IllegalArgumentException("Inputs and expected outputs must have the same size");
        }
    }

    public double[][] getInputs() {
        return copy(inputs);
    }

    public double[][] getExpectedOutputs() {
        return copy(expectedOutputs);
    }

    public int size() {
        return inputs.length;
    }

    private static double[][] validatedCopy(double[][] matrix, String name) {
        Objects.requireNonNull(matrix, name);
        if (matrix.length == 0) {
            throw new IllegalArgumentException(name + " must not be empty");
        }
        int width = Objects.requireNonNull(matrix[0], name).length;
        for (double[] row : matrix) {
            Values.vector(row, name);
            if (row.length != width) {
                throw new IllegalArgumentException(name + " must be rectangular");
            }
        }
        return copy(matrix);
    }

    private static double[][] copy(double[][] matrix) {
        double[][] result = new double[matrix.length][];
        for (int i = 0; i < matrix.length; i++) {
            result[i] = matrix[i].clone();
        }
        return result;
    }
}

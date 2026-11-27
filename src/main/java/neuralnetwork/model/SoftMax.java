package neuralnetwork.model;

import java.util.Arrays;

public final class SoftMax implements ActivationFunction {
    @Override
    public double activate(double[] z, int index) {
        Values.activation(z, index);
        double max = Arrays.stream(z).max().orElseThrow();
        double sum = 0.0;
        for (double value : z) {
            sum += Math.exp(value - max);
        }
        return Math.exp(z[index] - max) / sum;
    }
}

package neuralnetwork.model;

public final class Sigmoid implements ActivationFunction {
    @Override
    public double activate(double[] z, int index) {
        Values.activation(z, index);
        return 1.0 / (1.0 + Math.exp(-z[index]));
    }
}

package neuralnetwork.model;

public final class Identity implements ActivationFunction {
    @Override
    public double activate(double[] z, int index) {
        Values.activation(z, index);
        return z[index];
    }
}

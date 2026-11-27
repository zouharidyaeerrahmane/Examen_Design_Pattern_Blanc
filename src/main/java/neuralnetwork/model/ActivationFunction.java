package neuralnetwork.model;

@FunctionalInterface
public interface ActivationFunction {
    double activate(double[] z, int index);
}

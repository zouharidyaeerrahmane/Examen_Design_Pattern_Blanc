package neuralnetwork.model;

public final class InputLayer extends BaseLayer {
    @Override
    public double[] compute(double[] input, boolean training) {
        Values.vector(input, "input");
        if (input.length != neurons.size()) {
            throw new IllegalArgumentException("Input size must match the input layer");
        }
        return input.clone();
    }
}

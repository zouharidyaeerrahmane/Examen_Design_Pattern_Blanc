package neuralnetwork.model;

public final class TrainingState implements NetworkState {
    @Override
    public void train(NeuralNetwork network, TrainingData data) {
        throw new IllegalStateException("Training is already running");
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        throw new IllegalStateException("Prediction is forbidden during Training");
    }

    @Override
    public String getName() {
        return "Training";
    }
}

package neuralnetwork.model;

public final class ConstructionState implements NetworkState {
    @Override
    public void train(NeuralNetwork network, TrainingData data) {
        network.runTraining(data);
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        throw new IllegalStateException("Prediction requires the Trained state");
    }

    @Override
    public String getName() {
        return "Construction";
    }
}

package neuralnetwork.model;

public final class TrainedState implements NetworkState {
    @Override
    public void train(NeuralNetwork network, TrainingData data) {
        network.runTraining(data);
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        return network.forward(input, false);
    }

    @Override
    public String getName() {
        return "Trained";
    }
}

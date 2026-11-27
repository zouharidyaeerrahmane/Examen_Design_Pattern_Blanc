package neuralnetwork.model;

public interface NetworkState {
    void train(NeuralNetwork network, TrainingData data);

    double[] predict(NeuralNetwork network, double[] input);

    String getName();
}

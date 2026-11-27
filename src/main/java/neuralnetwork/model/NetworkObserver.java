package neuralnetwork.model;

@FunctionalInterface
public interface NetworkObserver {
    void update(NeuralNetwork network);
}

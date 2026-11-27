package neuralnetwork.model;

public final class Dashboard implements NetworkObserver {
    private String currentState = "Construction";
    private long stateChangeCount;

    @Override
    public void update(NeuralNetwork network) {
        currentState = network.getState().getName();
        stateChangeCount++;
        System.out.printf("[Dashboard] Etat : %s (notification %d)%n",
                currentState, stateChangeCount);
    }

    public void displayStatistics() {
        System.out.printf("[Dashboard] Etat courant : %s ; changements observes : %d%n",
                currentState, stateChangeCount);
    }
}

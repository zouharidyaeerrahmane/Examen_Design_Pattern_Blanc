package neuralnetwork.model;

public final class OldReLU implements OldActivation {
    @Override
    public float compute(float value) {
        return Math.max(0.0f, value);
    }
}

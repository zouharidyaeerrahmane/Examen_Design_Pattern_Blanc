package neuralnetwork.model;

import java.util.Objects;

public final class ActivationFactory {
    private ActivationFactory() {
    }

    public static ActivationFunction create(ActivationType type) {
        return switch (Objects.requireNonNull(type, "type")) {
            case SIGMOID -> new Sigmoid();
            case IDENTITY -> new Identity();
            case SOFTMAX -> new SoftMax();
            case LEGACY_RELU -> new ActivationAdapter(new OldReLU());
        };
    }
}

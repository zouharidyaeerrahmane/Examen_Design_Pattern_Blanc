package neuralnetwork.aop;

import java.util.Objects;

public final class SecurityContext {
    public enum Role {
        VIEWER, TRAINER
    }

    private static final ThreadLocal<Role> CURRENT_ROLE = new ThreadLocal<>();

    private SecurityContext() {
    }

    public static void signIn(Role role) {
        CURRENT_ROLE.set(Objects.requireNonNull(role, "role"));
    }

    public static void signOut() {
        CURRENT_ROLE.remove();
    }

    static Role currentRole() {
        return CURRENT_ROLE.get();
    }
}

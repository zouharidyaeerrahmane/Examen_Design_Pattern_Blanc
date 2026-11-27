package neuralnetwork.aop;

import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.annotation.DeclarePrecedence;

@Aspect
@DeclarePrecedence("neuralnetwork.aop.SecurityAspect, neuralnetwork.aop.LoggingAspect")
public class SecurityAspect {
    @Around("execution(* neuralnetwork.model.NeuralNetwork.addLayer(..))"
            + " || execution(* neuralnetwork.model.NeuralNetwork.train(..))"
            + " || execution(* neuralnetwork.model.NeuralNetwork.fit(..))"
            + " || execution(* neuralnetwork.model.NeuralNetwork.predict(..))"
            + " || execution(* neuralnetwork.model.NetworkState+.train(..))"
            + " || execution(* neuralnetwork.model.NetworkState+.predict(..))")
    public Object secure(ProceedingJoinPoint joinPoint) throws Throwable {
        String operation = joinPoint.getSignature().getName();
        checkAuthentication();
        checkPermission(operation);
        if (joinPoint.getSignature().getDeclaringTypeName().equals("neuralnetwork.model.NeuralNetwork")) {
            System.out.printf("[Security] Autorise : %s (%s)%n", operation, SecurityContext.currentRole());
        }
        return joinPoint.proceed();
    }

    private void checkAuthentication() {
        if (SecurityContext.currentRole() == null) {
            throw new SecurityException("Authentication required");
        }
    }

    private void checkPermission(String operation) {
        if (!operation.equals("predict") && SecurityContext.currentRole() != SecurityContext.Role.TRAINER) {
            throw new SecurityException("TRAINER role required for " + operation);
        }
    }
}

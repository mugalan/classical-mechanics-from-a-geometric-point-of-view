"""Intrinsic momentum PID adapter for the RigidBodySim API.

Add this class to rigid_body_sim.py, or import it from this module.
The simulator and controller are separate objects; no inheritance is required.
"""
import inspect
from types import SimpleNamespace
import numpy as np


class MomentumPID:
    """Intrinsic PID for SO(3) (fixed pivot) or R^3 x SO(3) (COM origin).

    The nominal controller requires a known external-force model (by default
    the simulator's registered model), an admissible reference and gains.
    Constraint and actuator maps default to no constraints and full actuation.
    Underactuated systems can use optional task-specific momentum allocation.

    Model callbacks:
      constraint_model(parameters,t,X,vel) -> (A, Adot)
      actuation_model(parameters,t,X,vel) -> B
      reference(t) -> dict(R, Omega, dotOmega, o, v, dotv), all optional;
          Omega and dotOmega are body-frame reference angular velocities.
      error_model(parameters,t,X,ref) -> (V, rho) in the selected dual space.
      task_model(parameters,t,X,vel) -> (V, rho, L, Ldot).
          For zero task-momentum regulation, mu = L @ pi and
          mu_dot is commanded by kp*rho - kd*mu + ki*z. Ldot is the
          total time derivative of L along the motion. rho is the
          task proportional error and z its ordinary integral.
          When provided, this callback replaces the default reference/error
          controller and full-distribution allocation. Task rank ensures
          allocation feasibility, not closed-loop stability.
      force_model follows the package's (parameters,X) or (mr,parameters,X)
          convention; returns (spatial moment, spatial force).

    Wrenches in the six-dimensional model are ordered (force, moment).
    The RigidBodySim callbacks continue to return (moment, force).
    """

    def __init__(self, mr, kp=1., kd=1., ki=.1, K=None,
                 position_weight=0., reference=None, force_model=None,
                 constraint_model=None, actuation_model=None,
                 error_model=None, task_model=None):
        self.mr = mr
        self.kp, self.kd, self.ki = map(float, (kp, kd, ki))
        if min(self.kp, self.kd, self.ki) <= 0:
            raise ValueError("PID gains must be positive.")
        self.K = np.eye(3) if K is None else np.asarray(K, dtype=float)
        if (self.K.shape != (3, 3) or not np.allclose(self.K, self.K.T)
                or np.min(np.linalg.eigvalsh(self.K)) <= 0):
            raise ValueError("K must be symmetric positive definite.")
        self.position_weight = float(position_weight)
        if self.position_weight < 0:
            raise ValueError("position_weight must be nonnegative.")
        self.reference = reference
        self.force_model = force_model
        self.constraint_model = constraint_model
        self.actuation_model = actuation_model
        self.error_model = error_model
        self.task_model = task_model
        self._running = False
        self._stage = None

    def set_reference(self, reference):
        self.reference = reference

    def set_force_model(self, force_model):
        """Set the controller's nominal load model, not the actual plant load."""
        self.force_model = force_model

    def set_constraint_model(self, model):
        self.constraint_model = model

    def set_actuation_model(self, model):
        self.actuation_model = model

    def set_error_model(self, model):
        self.error_model = model

    def set_task_model(self, model):
        """Select task momentum regulation; None restores full PID."""
        self.task_model = model

    @staticmethod
    def _dimension(parameters):
        if parameters.get("fixed_pivot", False):
            return 3
        if np.linalg.norm(parameters["CM"]) > 1e-12:
            raise ValueError("The moving-origin controller requires CM=0.")
        return 6

    @staticmethod
    def _vee(S):
        return np.array([S[2, 1], S[0, 2], S[1, 0]])

    def _load(self, fn, parameters, X):
        if not callable(fn):
            return np.zeros(3), np.zeros(3)
        sig = inspect.signature(fn)
        args = (parameters, X)
        try:
            sig.bind(*args)
        except TypeError:
            args = (self.mr, parameters, X)
            sig.bind(*args)
        tau, f = fn(*args)
        return np.asarray(tau, float).reshape(3), np.asarray(f, float).reshape(3)

    @staticmethod
    def _wrench(tau, f, n):
        return tau.copy() if n == 3 else np.r_[f, tau]

    def _reference(self, t):
        ref = {} if self.reference is None else self.reference(t)
        result = {"R": np.eye(3)}
        result.update({key: np.zeros(3) for key in
                       ("Omega", "dotOmega", "o", "v", "dotv")})
        result.update(ref)
        return {key: np.asarray(v, float) for key, v in result.items()}

    def initial_state(self, parameters, R=None, o=None, omega=None, v=None,
                      integral=None):
        n = self._dimension(parameters)
        R = np.eye(3) if R is None else np.asarray(R, float)
        o = np.zeros(3) if o is None else np.asarray(o, float)
        omega = np.zeros(3) if omega is None else np.asarray(omega, float)
        v = np.zeros(3) if v is None else np.asarray(v, float)
        p = (parameters["M"] * np.cross(omega, R @ parameters["CM"])
             if n == 3 else parameters["M"] * v)
        if integral is None and self.task_model is not None:
            raise ValueError("Specify the initial task integral (e.g. np.zeros(k)).")
        z = np.zeros(n) if integral is None else np.asarray(integral, float)
        return [[R, o], omega, p, z]

    def evaluate(self, parameters, t, X):
        """Evaluate one stage; no state mutation or integration.

        In task mode, pe is -mu, fd is None, and task contains the task
        momentum, effective actuation map and actual dynamics residual.
        allocation_error measures the nominal allocation residual.
        """
        n = self._dimension(parameters)
        R, o = X[0]
        omega, p, z = (np.asarray(a, float) for a in X[1:])
        if self.task_model is None and z.shape != (n,):
            raise ValueError(f"Integral state Xc must have shape ({n},).")

        M, I = parameters["M"], np.asarray(parameters["II"], float)
        J_R = R @ I @ R.T
        W = self.mr.hat_matrix(omega)
        Jdot_R = W @ J_R - J_R @ W
        if n == 3:
            J, Jdot, vel = J_R, Jdot_R, omega
        else:
            J = np.zeros((6, 6))
            J[:3, :3], J[3:, 3:] = M * np.eye(3), J_R
            Jdot = np.zeros_like(J)
            Jdot[3:, 3:] = Jdot_R
            vel = np.r_[p / M, omega]
        pi = J @ vel

        # Constraints and actuation are mechanical model callbacks.
        if self.constraint_model is None:
            A, Adot = np.zeros((0, n)), np.zeros((0, n))
        else:
            A, Adot = self.constraint_model(parameters, t, X, vel)
            A, Adot = np.asarray(A, float), np.asarray(Adot, float)
        if A.ndim != 2 or A.shape[1] != n or Adot.shape != A.shape:
            raise ValueError("A and Adot must have equal shape (m,n).")
        if len(A) and np.linalg.matrix_rank(A) != len(A):
            raise ValueError("Constraint rows must be independent.")
        B = (np.eye(n) if self.actuation_model is None else
             np.asarray(self.actuation_model(parameters, t, X, vel), float))
        if B.ndim != 2 or B.shape[0] != n:
            raise ValueError("B must have n rows.")

        # Force projection, used by the controller only.
        if len(A):
            JinvAT = np.linalg.solve(J, A.T)
            H = A @ JinvAT
            Q = np.linalg.solve(H, A).T
            P = np.eye(n) - Q @ JinvAT.T
        else:
            P = np.eye(n)

        # Actual plant loads are distinct from the nominal controller model.
        actual = (self._actual_force_model if self._running else
                  getattr(self.mr, "externalForceModel", None))
        tau_e, f_e = self._load(actual, parameters, X)
        fe = self._wrench(tau_e, f_e, n)
        if self.force_model is None or self.force_model is actual:
            fe_bar = fe.copy()
        else:
            tau_bar, f_bar = self._load(self.force_model, parameters, X)
            fe_bar = self._wrench(tau_bar, f_bar, n)

        ref = self._reference(t)
        Re = ref["R"] @ R.T
        er = ref["o"] - o
        transported = R @ (I @ ref["Omega"])
        peR = transported - pi[-3:]
        FrR = R @ (I @ ref["dotOmega"]) + np.cross(omega, transported)
        if n == 3:
            pe, Fr = peR, FrR
        else:
            pe = np.r_[M * ref["v"] - p, peR]
            Fr = np.r_[M * ref["dotv"], FrR]

        task = None
        if self.task_model is None:
            # Default smooth attitude potential; optional translational objective.
            if self.error_model is None:
                V = max(0., .5 * np.trace(self.K @ (np.eye(3) - Re)))
                rhoR = self._vee(.5 * (Re @ self.K - self.K @ Re.T))
                rho = rhoR
                if n == 6:
                    V += .5 * self.position_weight * (er @ er)
                    rho = np.r_[self.position_weight * er, rhoR]
            else:
                V, rho = self.error_model(parameters, t, X, ref)
                rho = np.asarray(rho, float)
            if rho.shape != (n,):
                raise ValueError(f"The proportional error must have shape ({n},).")

            # Universal nominal PID law and effective control allocation.
            fd = Fr - fe_bar + self.kp * rho + self.kd * pe + self.ki * z
            PB = P @ B
            if np.linalg.matrix_rank(PB) != n - len(A):
                raise ValueError("Not fully actuated relative to the distribution.")
            u = np.linalg.lstsq(PB, P @ fd, rcond=None)[0]
            fu = B @ u

        else:
            V, rho, L, Ldot = self.task_model(parameters, t, X, vel)
            L, Ldot, rho = (np.asarray(x, dtype=float) for x in (L, Ldot, rho))
            if L.ndim != 2 or L.shape[1] != n or L.shape[0] == 0:
                raise ValueError("Task map L must have shape (k,n), k > 0.")
            k = L.shape[0]
            if Ldot.shape != L.shape:
                raise ValueError("Invalid task map.")
            if rho.shape != (k,) or z.shape != (k,):
                raise ValueError("Invalid task error or integral dimension.")
            mu = L @ pi
            demand = self.kp*rho - self.kd*mu + self.ki*z
            drift = (-Q @ (Adot @ vel - A @ np.linalg.solve(J, Jdot @ vel))
                     if len(A) else np.zeros(n))
            F = Ldot @ pi + L @ (P @ fe_bar + drift)
            C = L @ P @ B
            if np.linalg.matrix_rank(C) != k:
                raise ValueError("Task is not fully actuated.")
            u = np.linalg.lstsq(C, demand-F, rcond=None)[0]
            fu = B @ u
            fd = None
            pe = -mu
            task = SimpleNamespace(mu=mu, C=C, demand=demand,
                                   L=L, Ldot=Ldot)

        # Physical reaction from the differentiated velocity constraint,
        # independent of the projected momentum equation.
        applied = fe + fu
        if len(A):
            b = Adot @ vel - A @ np.linalg.solve(J, Jdot @ vel)
            lam = -np.linalg.solve(H, A @ np.linalg.solve(J, applied) + b)
            fc = A.T @ lam
        else:
            fc = np.zeros(n)

        # Convert the actual wrench and physical reaction to package order.
        if n == 3:
            external_load = (tau_e + fc, f_e)
            actuator_load = (fu, np.zeros(3))
        else:
            external_load = (tau_e + fc[3:], f_e + fc[:3])
            actuator_load = (fu[3:], fu[:3])

        if task is None:
            allocation_error = np.linalg.norm(P @ (fu - fd))
        else:
            task.mu_dot = task.Ldot @ pi + task.L @ (fe + fu + fc)
            task.residual = np.linalg.norm(task.mu_dot - task.demand)
            allocation_error = np.linalg.norm(task.C @ u - (task.demand - F))

        return SimpleNamespace(
            R=R, o=o, Re=Re, V=V, rho=rho, pe=pe, pi=pi, vel=vel,
            J=J, A=A, B=B, P=P, fd=fd, u=u,
            fe=fe, fe_model=fe_bar, fu=fu, reaction=fc,
            external_load=external_load, actuator_load=actuator_load,
            constraint=np.linalg.norm(A @ vel), power=fc @ vel,
            task=task, allocation_error=allocation_error
        )

    def _external_load(self, parameters, X):
        return self._stage.external_load

    def _actuator(self, parameters, t, X, taue, fe):
        return self._stage.actuator_load

    def _dynamics(self, parameters, t, X):
        previous = self._stage
        self._stage = self.evaluate(parameters, t, X)
        try:
            rates = list(self._original_dynamics(parameters, t, X))
            rates[-1] = self._stage.rho.copy()
            return rates
        finally:
            self._stage = previous

    def run(self, dt, Tmax, parameters, ICs):
        """Use the existing RKMK integrator; restore callbacks on exit."""
        if self._running:
            raise RuntimeError("The controller is already running.")
        mr = self.mr
        missing = object()
        names = ("externalForceModel", "actuator", "rigid_body_system")
        original = {name: vars(mr).get(name, missing) for name in names}
        self._actual_force_model = getattr(mr, "externalForceModel", None)
        self._original_dynamics = mr.rigid_body_system
        self._running = True
        try:
            initial = self.evaluate(parameters, 0., ICs)
            if initial.constraint > 1e-9:
                raise ValueError("Initial velocity does not satisfy A @ vel = 0.")
            mr.set_external_force_model(self._external_load)
            mr.set_actuator(self._actuator)
            mr.rigid_body_system = self._dynamics
            self.trajectory = mr.runga_kutta_method(dt, Tmax, parameters, ICs)
            self.times = np.asarray(mr.times).copy()
            return self.trajectory
        finally:
            for name, value in original.items():
                if value is missing:
                    vars(mr).pop(name, None)
                else:
                    setattr(mr, name, value)
            self._stage = None
            self._running = False

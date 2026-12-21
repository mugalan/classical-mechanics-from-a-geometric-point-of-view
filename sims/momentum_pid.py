"""Unified intrinsic momentum PID for RigidBodySim.

Implements the left-invariant configuration error, constant virtual inertia,
transverse projection, and projection compensation of the revised manuscript.
Supports SO(3) about a fixed pivot and R^3 x SO(3) with COM origin.

The simulator remains responsible for Newton--Euler dynamics and RKMK integration.
No inheritance, plotting dependency, or import of sims is required.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace
import numpy as np

__all__ = ["MomentumPID"]


def _blockdiag(A, B):
    return np.block([[A, np.zeros((len(A), len(B)))],
                     [np.zeros((len(B), len(A))), B]])


class MomentumPID:
    """Intrinsic PID adapter for an existing RigidBodySim instance.

    Parameters
    ----------
    mr : RigidBodySim
        Simulator instance. Its public state is [[R,o], omega, p, z].
    kp, kd, ki : float
        Positive gains satisfying kp*kd > ki.
    K : (3,3) array, optional
        Symmetric positive definite attitude error weight (default identity).
    position_weight : float
        Nonnegative weight for quadratic translation error; default zero.
        For a partial objective, specify the unregulated tangent directions
        separately via transverse_model, if nonzero admissible directions exist.
    reference : callable(t) -> dict
        Keys R, Omega, dotOmega, o, v, dotv are optional; default identity
        attitude and zero position/velocities. Omega and dotOmega are BODY
        angular velocity and its derivative at the reference. v and dotv are
        spatial translational velocity and acceleration.
    force_model : callable
        Nominal external load model, (parameters,X) or (mr,parameters,X),
        returning (spatial moment about the origin, spatial force).
        If omitted, the registered simulator external model is assumed exact
        except for explicitly injected body_disturbance.
    constraint_model : callable(parameters,t,X,vel) -> (A, Adot)
        Physical velocity constraints A @ vel = 0; Adot is the TOTAL time
        derivative along the measured motion. Rows must be independent.
        Default: no additional constraints.
    actuation_model : callable(parameters,t,X,vel) -> B
        Maps actual actuator inputs to physical spatial wrenches, default I.
    error_model : callable(parameters,t,X,ref) -> (V, rho)
        Optional error function and right-trivialized differential in the
        VIRTUAL representation, with e = g^{-1}g_r. rho has dimension n.
    transverse_model : callable(parameters,t,X,vel) -> (Atask, Ataskdot)
        Additional rows, NOT mechanical constraints. Their intersection with
        ker(A) describes the inertia-orthogonal complement of the selected
        unregulated tangent directions. For a tangent frame E_parallel, use
        Atask = E_parallel.T @ J and differentiate that expression. If no
        admissible tangential motion is to be excluded, omit the callback.
        The stacked [A; Atask] must have independent rows.
        The Segway uses Atask = [h_f.T, 0] (mass factor is immaterial).
    actual_force_model : callable, optional
        Actual external load, same signature as force_model. If omitted, use
        mr.externalForceModel if registered, otherwise the nominal model.
    body_disturbance : array, optional
        Constant hidden simulation load, added to the actual plant AFTER
        allocation. Shape (3,) for SO(3) or (6,) for R^3 x SO(3).
        On the direct product, translation components are spatial, angular
        components body-fixed. This vector is never used by nominal control.
    task_model : None
        Obsolete task-specific momentum allocation; non-None raises an explicit
        migration error. Use transverse_model with the common controller.

    Six-dimensional forces/momenta are ordered (force, moment).
    RigidBodySim load callbacks return (moment, force).
    The integral z always has full virtual dual dimension (3 or 6).
    A successful rank test ensures pointwise allocation, not stability.
    """

    def __init__(self, mr, kp=1., kd=1., ki=.1, K=None,
                 position_weight=0., reference=None, force_model=None,
                 constraint_model=None, actuation_model=None,
                 error_model=None, task_model=None, *,
                 transverse_model=None, actual_force_model=None,
                 body_disturbance=None):
        self.mr = mr
        self.kp, self.kd, self.ki = map(float, (kp, kd, ki))
        gains = np.array([self.kp, self.kd, self.ki])
        if not np.isfinite(gains).all() or np.min(gains) <= 0:
            raise ValueError("PID gains must be finite and positive.")
        if self.kp*self.kd <= self.ki:
            raise ValueError("The revised controller requires kp*kd > ki.")
        self.alpha = self.ki/self.kd
        self.kappa = self.kp-self.alpha
        self.K = np.eye(3) if K is None else np.asarray(K, float)
        if (self.K.shape != (3, 3) or not np.isfinite(self.K).all()
                or not np.allclose(self.K, self.K.T)
                or np.min(np.linalg.eigvalsh(self.K)) <= 0):
            raise ValueError("K must be symmetric positive definite.")
        self.position_weight = float(position_weight)
        if not np.isfinite(self.position_weight) or self.position_weight < 0:
            raise ValueError("position_weight must be nonnegative and finite.")
        self.reference = reference
        self.force_model = force_model
        self.constraint_model = constraint_model
        self.actuation_model = actuation_model
        self.error_model = error_model
        self.transverse_model = transverse_model
        self.actual_force_model = actual_force_model
        self.set_body_disturbance(body_disturbance)
        self.set_task_model(task_model)
        self._running = False
        self._stage = None

    def set_reference(self, reference):
        self.reference = reference

    def set_force_model(self, force_model):
        """Set the nominal load model, not the actual plant load."""
        self.force_model = force_model

    def set_actual_force_model(self, model):
        self.actual_force_model = model

    def set_body_disturbance(self, d0):
        """Set a hidden constant virtual force for simulation only."""
        self.body_disturbance = None if d0 is None else np.array(d0, float, copy=True)
        if self.body_disturbance is not None and not np.isfinite(self.body_disturbance).all():
            raise ValueError("body_disturbance must be finite.")

    def set_constraint_model(self, model):
        self.constraint_model = model

    def set_actuation_model(self, model):
        self.actuation_model = model

    def set_error_model(self, model):
        self.error_model = model

    def set_transverse_model(self, model):
        self.transverse_model = model

    def set_task_model(self, model):
        if model is not None:
            raise ValueError("Legacy task_model is not the revised intrinsic PID. "
                             "Supply transverse_model returning (Atask, Ataskdot); "
                             "integral state now has dimension 3 or 6.")
        self.task_model = None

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
        if fn is None:
            return np.zeros(3), np.zeros(3)
        if not callable(fn):
            raise TypeError("The force model must be callable.")
        sig = inspect.signature(fn)
        args = (parameters, X)
        try:
            sig.bind(*args)
        except TypeError:
            args = (self.mr, parameters, X)
            sig.bind(*args)
        tau, f = fn(*args)
        return np.asarray(tau, float).reshape(3), np.asarray(f, float).reshape(3)

    def _plant_model(self):
        if self._running:
            return self._actual_force_model
        if self.actual_force_model is not None:
            return self.actual_force_model
        fn = getattr(self.mr, "externalForceModel", None)
        return self.force_model if fn is None else fn

    @staticmethod
    def _wrench(tau, f, n):
        return tau.copy() if n == 3 else np.r_[f, tau]

    def _reference(self, t):
        result = {"R": np.eye(3)}
        result.update({key: np.zeros(3) for key in
                       ("Omega", "dotOmega", "o", "v", "dotv")})
        if self.reference is not None:
            result.update(self.reference(t))
        result = {key: np.asarray(value, float) for key, value in result.items()}
        if result["R"].shape != (3, 3):
            raise ValueError("Reference R must have shape (3,3).")
        for key in ("Omega", "dotOmega", "o", "v", "dotv"):
            if result[key].shape != (3,):
                raise ValueError(f"Reference {key} must have shape (3,).")
        return result

    def initial_state(self, parameters, R=None, o=None, omega=None, v=None,
                      integral=None):
        n = self._dimension(parameters)
        R = np.eye(3) if R is None else np.asarray(R, float)
        o = np.zeros(3) if o is None else np.asarray(o, float)
        omega = np.zeros(3) if omega is None else np.asarray(omega, float)
        v = np.zeros(3) if v is None else np.asarray(v, float)
        p = (parameters["M"] * np.cross(omega, R @ parameters["CM"])
             if n == 3 else parameters["M"] * v)
        z = np.zeros(n) if integral is None else np.asarray(integral, float)
        if z.shape != (n,):
            raise ValueError(f"Integral must have shape ({n},).")
        return [[R, o], omega, p, z]

    @staticmethod
    def _rows(callback, parameters, t, X, vel, n):
        if callback is None:
            return np.zeros((0, n)), np.zeros((0, n))
        A, Adot = (np.asarray(a, float) for a in callback(parameters, t, X, vel))
        if A.ndim != 2 or A.shape[1] != n or Adot.shape != A.shape:
            raise ValueError("Constraint rows and derivatives must have shape (m,n).")
        if not np.isfinite(A).all() or not np.isfinite(Adot).all():
            raise ValueError("Constraint rows and derivatives must be finite.")
        return A, Adot

    @staticmethod
    def projection(J, A):
        """Momentum projection and multiplier map; J is symmetric positive definite."""
        if not len(A):
            return np.eye(len(J)), np.zeros((len(J), 0))
        U = np.linalg.solve(J, A.T).T
        Q = np.linalg.solve(A @ U.T, A).T
        return np.eye(len(J)) - Q @ U, Q

    @staticmethod
    def transverse_projection(Iv, A, Adot):
        """Analytic projection derivative in the constant virtual inertia metric."""
        T, Q = MomentumPID.projection(Iv, A)
        if not len(A):
            return T, np.zeros_like(T)
        U = np.linalg.solve(Iv, A.T).T
        Udot = np.linalg.solve(Iv, Adot.T).T
        W = A @ U.T
        Wdot = Adot @ U.T + A @ Udot.T
        Qdot = np.linalg.solve(W, (Adot.T - Q @ Wdot).T).T
        return T, -Qdot @ U - Q @ Udot

    def control(self, parameters, t, X):
        """Evaluate the nominal controller only; no reaction or hidden-load injection."""
        n = self._dimension(parameters)
        R, o = (np.asarray(a, float) for a in X[0])
        omega, p, z = (np.asarray(a, float) for a in X[1:])
        if z.shape != (n,):
            raise ValueError(f"Integral state Xc must have shape ({n},).")
        M, I = float(parameters["M"]), np.asarray(parameters["II"], float)
        if M <= 0:
            raise ValueError("Mass must be positive.")
        RdotT = -R.T @ self.mr.hat_matrix(omega)
        if n == 3:
            Iv, H, Hdot, vel = I, R.T, RdotT, omega
        else:
            Iv = _blockdiag(M*np.eye(3), I)
            H = _blockdiag(np.eye(3), R.T)
            Hdot = _blockdiag(np.zeros((3, 3)), RdotT)
            vel = np.r_[p/M, omega]
        J = H.T @ Iv @ H
        Jdot = Hdot.T @ Iv @ H + H.T @ Iv @ Hdot
        pi = J @ vel
        A, Adot = self._rows(self.constraint_model, parameters, t, X, vel, n)
        Atask, Ataskdot = self._rows(self.transverse_model, parameters, t, X, vel, n)
        At = np.vstack((A, Atask))
        Atdot = np.vstack((Adot, Ataskdot))
        if len(At) and np.linalg.matrix_rank(At) != len(At):
            raise ValueError("Mechanical and transverse rows must be independent.")
        B = (np.eye(n) if self.actuation_model is None else
             np.asarray(self.actuation_model(parameters, t, X, vel), float))
        if B.ndim != 2 or B.shape[0] != n or not np.isfinite(B).all():
            raise ValueError("B must be a finite matrix with n rows.")
        P, Q = self.projection(J, A)
        # H is the matrix representation of Ad_{g^{-1}} and its coadjoint
        # action. Atask rows restrict the controller, not the physical plant.
        T, Tdot = self.transverse_projection(Iv, At @ H.T,
                                              Atdot @ H.T + At @ Hdot.T)

        ref = self._reference(t)
        Re = R.T @ ref["R"]
        er = ref["o"] - o
        wr = ref["R"] @ ref["Omega"]
        wrdot = ref["R"] @ ref["dotOmega"]
        gyro = np.cross(omega, pi[-3:])
        if n == 3:
            ref_vel, ref_acc = wr, wrdot
        else:
            ref_vel, ref_acc = np.r_[ref["v"], wr], np.r_[ref["dotv"], wrdot]
            gyro = np.r_[np.zeros(3), gyro]
        omegae = H @ (ref_vel - vel)
        pe = Iv @ omegae

        if self.error_model is None:
            V = max(0., .5*np.trace(self.K @ (np.eye(3) - Re)))
            rho = self._vee(.5*(Re @ self.K - self.K @ Re.T))
            if n == 6:
                V += .5*self.position_weight*(er @ er)
                rho = np.r_[self.position_weight*er, rho]
        else:
            V, rho = self.error_model(parameters, t, X, ref)
            V, rho = float(V), np.asarray(rho, float)
        if rho.shape != (n,) or not np.isfinite(rho).all() or not np.isfinite(V):
            raise ValueError(f"Error model must provide finite V and rho of shape ({n},).")

        r = T @ rho
        y = T @ pe
        s = T @ (pe + self.alpha*z)
        ell = T @ Tdot @ (pe + self.alpha*z)
        nominal = self.force_model if self.force_model is not None else self._plant_model()
        tau_bar, f_bar = self._load(nominal, parameters, X)
        fe_bar = self._wrench(tau_bar, f_bar, n)
        b = Adot @ vel - A @ np.linalg.solve(J, Jdot @ vel)
        drift = -Q @ b  # Pdot @ pi for admissible state
        # Full nominal virtual drift in the manuscript. Transverse allocation
        # could equivalently omit P and drift: T H P = T H and T H drift = 0.
        a = Iv @ (Hdot @ ref_vel + H @ ref_acc) + H @ (gyro - P @ fe_bar - drift)
        fd = a + ell + self.kp*rho + self.kd*pe + self.ki*z
        effective = T @ H @ B
        dim = n-len(At)
        if dim == 0:
            u, rank = np.zeros(B.shape[1]), 0
        else:
            u, _, rank, _ = np.linalg.lstsq(effective, T @ fd, rcond=1e-10)
            if rank != dim:
                raise ValueError(f"Loss of actuation transversality: rank {rank}, required {dim}.")
        fu = B @ u
        alloc_error = np.linalg.norm(effective @ u-T @ fd)
        return SimpleNamespace(R=R, o=o, Re=Re, V=V, rho=rho, pe=pe,
            pi=pi, mom=pi, vel=vel, z=z, omegae=omegae,
            Iv=Iv, J=J, Jdot=Jdot, H=H, Hdot=Hdot,
            A=A, Adot=Adot, Atask=Atask, Ataskdot=Ataskdot, B=B,
            P=P, Q=Q, T=T, Tdot=Tdot, b=b, drift=drift,
            r=r, y=y, s=s, ell_s=ell, alpha=self.alpha, kappa=self.kappa,
            a=a, fd=fd, u=u, fu=fu, fe_model=fe_bar,
            ref=ref, ref_vel=ref_vel, ref_acc=ref_acc, nominal_load=(tau_bar,f_bar),
            nominal_callback=nominal, rank=rank, dim_transverse=dim,
            allocation_error=alloc_error, alloc_error=alloc_error)

    def evaluate(self, parameters, t, X):
        """Evaluate nominal controller and physical plant, without integrating.

        pe, rho, r and z use the virtual representation; pi, fu, fe, reaction
        use the physical spatial representation. angle is in degrees.
        """
        q = self.control(parameters, t, X)
        n = len(q.pe)
        actual = self._plant_model()
        tau_e, f_e = (q.nominal_load if actual is q.nominal_callback
                      else self._load(actual, parameters, X))
        d0 = np.zeros(n) if self.body_disturbance is None else self.body_disturbance
        if d0.shape != (n,):
            raise ValueError(f"body_disturbance must have shape ({n},).")
        disturbance = q.H.T @ d0
        tau_e = tau_e + disturbance[-3:]
        if n == 6:
            f_e = f_e + disturbance[:3]
        q.fe = self._wrench(tau_e, f_e, n)
        q.actual = q.fe
        q.disturbance = disturbance
        q.d_b = q.H @ (q.fe - q.fe_model)
        # Calculate real mechanical reaction from A @ vel = 0. Atask is
        # deliberately absent: it is an objective, not a reaction constraint.
        q.reaction = -q.Q @ (q.A @ np.linalg.solve(q.J, q.fe + q.fu) + q.b)
        q.momdot = q.fe + q.fu + q.reaction
        q.constraint = np.linalg.norm(q.A @ q.vel)
        q.power = float(q.reaction @ q.vel)
        if n == 3:
            q.external_load = (tau_e + q.reaction, f_e)
            q.actuator_load = (q.fu, np.zeros(3))
        else:
            q.external_load = (tau_e + q.reaction[3:], f_e + q.reaction[:3])
            q.actuator_load = (q.fu[3:], q.fu[:3])
        q.angle = np.degrees(np.arctan2(np.linalg.norm(self._vee((q.Re-q.Re.T)/2.)),
                                       np.clip((np.trace(q.Re)-1.)/2., -1., 1.)))
        q.task = None  # legacy diagnostic attribute; common control only
        return q

    def diagnostics(self, parameters, t, X, d0=None):
        """Check the exact shifted virtual error and Lyapunov identities.

        d0 is an analysis offset, never an input to the control law. If omitted,
        use the injected body_disturbance (or zero when not configured).
        The total residual may differ from this offset. q.chi is the measured
        proportional-power mismatch; for a custom error model the identity
        assumes its differential is rho and it has no extra explicit time term.
        """
        q = self.evaluate(parameters, t, X)
        if d0 is None:
            d0 = np.zeros_like(q.pe) if self.body_disturbance is None else self.body_disturbance
        d0 = np.asarray(d0, float)
        if d0.shape != q.pe.shape:
            raise ValueError("Diagnostic shift must match virtual dimension.")
        norm = lambda x: np.sqrt(max(0., x @ np.linalg.solve(q.Iv, x)))
        zt = q.z + d0/self.ki
        st = q.s + q.T @ d0/self.kd
        eps = q.T @ (q.d_b-d0) - q.T @ q.Tdot @ d0/self.kd
        # Independently reconstruct the virtual acceleration from actual loads.
        veldot = np.linalg.solve(q.J, q.momdot-q.Jdot @ q.vel)
        pedot = q.Iv @ (q.Hdot @ (q.ref_vel-q.vel)
                        + q.H @ (q.ref_acc-veldot))
        sdot = q.Tdot @ (q.pe+self.alpha*zt) + q.T @ (pedot+self.alpha*q.r)
        q.dyn_residual = norm(sdot-(q.Tdot @ st-self.kappa*q.r-self.kd*st-eps))
        Vdot = q.rho @ q.omegae
        q.chi = float(Vdot-q.r @ np.linalg.solve(q.Iv, q.y))
        q.W = q.V+norm(st)**2/(2*self.kappa)+self.alpha*norm(zt)**2/2
        q.Wdot = float(Vdot+st @ np.linalg.solve(q.Iv, sdot)/self.kappa
                       + self.alpha*zt @ np.linalg.solve(q.Iv, q.r))
        q.W_residual = abs(q.Wdot+self.kd*norm(st)**2/self.kappa
                           +st @ np.linalg.solve(q.Iv, eps)/self.kappa-q.chi)
        q.epsilon = eps
        q.eps_norm = norm(eps)
        q.bias_error = norm(q.T @ (self.ki*q.z+d0))
        q.y_norm = norm(q.y)
        return q

    def _external_load(self, parameters, X):
        return self._stage.external_load

    def _actuator(self, parameters, t, X, taue, fe):
        return self._stage.actuator_load

    def _dynamics(self, parameters, t, X):
        previous = self._stage
        self._stage = self.evaluate(parameters, t, X)
        try:
            rates = list(self._original_dynamics(parameters, t, X))
            rates[-1] = self._stage.r.copy()
            return rates
        finally:
            self._stage = previous

    def run(self, dt, Tmax, parameters, ICs):
        """Integrate using original package RKMK, restoring callbacks on exit.

        Returns the native trajectory, including t=0. Times are self.times.
        This temporarily changes simulator callbacks; do not share mr between
        simultaneous controller runs.
        """
        if self._running:
            raise RuntimeError("The controller is already running.")
        mr = self.mr
        missing = object()
        names = ("externalForceModel", "actuator", "rigid_body_system")
        original = {name: vars(mr).get(name, missing) for name in names}
        self._actual_force_model = self._plant_model()
        self._original_dynamics = mr.rigid_body_system
        self._running = True
        try:
            if self.evaluate(parameters, 0., ICs).constraint > 1e-9:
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
            self._actual_force_model = None
            self._original_dynamics = None

    def sample(self, parameters, samples=701, d0=None):
        """Sample the last trajectory and evaluate diagnostics for Plotly."""
        if not hasattr(self, "trajectory"):
            raise RuntimeError("Run the controller before sampling.")
        if int(samples) < 1:
            raise ValueError("samples must be positive.")
        ii = np.unique(np.linspace(0, len(self.trajectory)-1,
                                   min(int(samples), len(self.trajectory))).round().astype(int))
        states = [self.trajectory[i] for i in ii]
        times = self.times[ii]
        logs = [self.diagnostics(parameters, t, X, d0) for t, X in zip(times, states)]
        return SimpleNamespace(t=times, states=states, logs=logs, simulator=self.mr)

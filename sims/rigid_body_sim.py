"""Rigid-body mechanics, numerical simulation and Plotly visualization.

Notation matches the lecture notes. R maps body components to spatial
components, so x = o + R @ X. The spatial momentum state is
[[R, o], omega, p, Xc]. In particular, p is linear momentum, not velocity.

Use animated_cube_with_momentum with a state history for a block, or
animate_body_spatial_angular_velocity_momentum with precomputed arrays.
General ODE models and their animations are grouped separately below.
"""

import numpy as np
import scipy as sp
from numpy import linalg as LA
from scipy.integrate import odeint
import math
from numpy import linalg
import sympy
from copy import deepcopy

from sympy import symbols
from sympy import *
from sympy.physics.mechanics import dynamicsymbols, init_vprinting
init_vprinting(pretty_print=True)

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Callable, Any


class RigidBodySim:
    """Work with rotations, spatial momentum states and simulation histories.

    The body origin O' may move independently of the center of mass C.
    Use the same reference point for geometry, forces' moments and inertia:
        CM : displacement from O' to C, in body axes
        II : inertia about O', in body axes
        M  : mass
    Use fixed_pivot=True for a stationary pivot. The spatial linear momentum
    of the body need not vanish even when its pivot is at rest.

    Call runga_kutta_method to integrate the state directly, or use
    simulating_a_cube to generate block poses as well. Both store
    self.trajectory and self.times for later visualization.
    """

    def __init__(self):
        """Initialize an empty current state and simulation history."""
        self.state =[]
        self.trajectory =[]
        pass

    # ------------------------------------------------------------------------
    # 1. Rigid-body basics: rotations, frames and block geometry
    # ------------------------------------------------------------------------

    def hat_matrix(self, x):
        """Return the 3 x 3 skew-symmetric matrix associated with x.

        For flat three-component arrays x and y, hat_matrix(x) @ y is
        np.cross(x, y). The signs follow the right-hand rule.
        """
        return np.array([
            [0., -x[2], x[1]],
            [x[2],  0., -x[0]],
            [-x[1], x[0],  0.]
        ])

    def q_from_axis_angles(self, theta, unit_axis):
        """Return a scalar-first unit quaternion for a right-handed rotation.

        theta is the angle in radians. Supply unit_axis as a flat, normalized
        array of shape (3,). This method does not normalize the axis.
        The result is [cos(theta/2), sin(theta/2) * unit_axis] flattened to (4,).
        """
        # Compute the scalar part of the quaternion (cosine of half the rotation angle)
        scalar_part = np.cos(theta / 2)

        # Compute the vector part of the quaternion (sine of half the rotation angle times the unit axis)
        three_by_one_matrix_part = np.sin(theta / 2) * np.array(unit_axis)

        # Combine scalar and vector parts into a single quaternion
        return np.concatenate(([scalar_part], three_by_one_matrix_part))

    def r_from_quaternions(self, q):
        """Convert a unit quaternion [q0, q1, q2, q3] to a rotation matrix.

        q0 is the scalar component. Supply a normalized array of shape (4,).
        The returned 3 x 3 matrix maps body components to spatial components
        when q represents the orientation of the body in the spatial frame.
        """
        # Extract the scalar part of the quaternion (q0)
        q0 = q[0]

        # Extract the direction part and reshape it into a 3x1 matrix
        w = q[1:] #.reshape((3, 1))

        # Compute the rotation matrix using the quaternion formula
        return (
            np.identity(3) +
            2 * q0 * self.hat_matrix(w) +
            2 * self.hat_matrix(w) @ self.hat_matrix(w)
        )

    def exp_map(self, phi):
        """Return exp(hat_matrix(phi)) as a 3 x 3 rotation matrix.

        phi is a three-component rotation increment. Its norm gives the angle
        in radians. A normalized scalar-first quaternion handles small angles,
        including phi = 0. A spatial increment acts by left multiplication:
        R_new = exp_map(phi) @ R_old.
        """

        phi = np.asarray(phi, float).reshape(3,)
        th = np.linalg.norm(phi)
        if th < 1e-8:
            # small-angle quaternion approx: [1 - th^2/8, 0.5*phi]
            q0 = 1.0 - (th*th)/8.0
            qv = 0.5 * phi
        else:
            n  = phi / th
            q0 = np.cos(th/2.0)
            qv = np.sin(th/2.0) * n

        q = np.concatenate(([q0], qv))
        q /= np.linalg.norm(q)
        return self.r_from_quaternions(q)

    def _Phi_SO3(self, omega: np.ndarray) -> np.ndarray:
        """Evaluate the SO(3) left Jacobian for a rotation increment.

        The input omega contains three rotation coordinates in radians.
        For W = hat_matrix(omega) and theta = norm(omega), the regular branch
        returns I + (1 - cos(theta))/theta**2 W
                  + (theta - sin(theta))/theta**3 W**2 (matrix powers).
        The existing branch below 1e-8 uses I + W/2 + W**2/12; its quadratic
        coefficient differs from the left Jacobian's Taylor coefficient 1/6.
        The RKMK stage evaluates its own inverse-Jacobian approximation.
        """
        omega = np.asarray(omega, dtype=float).reshape(3,)
        I3 = np.eye(3)
        theta = np.linalg.norm(omega)

        if theta < 1e-8:
            # Small-angle Taylor expansion (accurate up to O(theta^3))
            w_hat = self.hat_matrix(omega)
            return I3 + 0.5 * w_hat + (1.0 / 12.0) * (w_hat @ w_hat)
        else:
            w_hat = self.hat_matrix(omega)
            A = (1 - np.cos(theta)) / (theta**2)
            B = (theta - np.sin(theta)) / (theta**3)
            return I3 + A * w_hat + B * (w_hat @ w_hat)

    def rotation_matrix_2_euler_angles(self, R):
        """Extract (phi, theta, psi) in radians from a 3 x 3 rotation matrix.

        Away from the singularities the convention is 3-1-3:
        R = R3(phi) @ R1(theta) @ R3(psi), with theta in (0, pi).
        At theta = 0 or pi the outer angles are not separately determined.
        The existing singular branches set psi = 0; check reconstruction
        before using those branches for a round trip.
        """
        # Check the third row, third column element to determine the rotation scenario
        if R[2, 2] < 1:  # General case: not gimbal lock
            if R[2, 2] > -1:  # Unique solution
                phi = np.pi - math.atan2(R[0, 2], R[1, 2])  # Rotation about z-axis
                theta = math.acos(R[2, 2])  # Rotation about y-axis
                psi = np.pi - math.atan2(R[2, 0], -R[2, 1])  # Rotation about x-axis
                return phi, theta, psi
            # Gimbal lock: theta = π
            phi = -math.atan2(R[0, 1], -R[0, 0])  # Rotation about z-axis
            return phi, np.pi, 0
        # Gimbal lock: theta = 0
        phi = math.atan2(R[0, 1], R[0, 0])  # Rotation about z-axis
        return phi, 0, 0

    def re3_equals_gamma(self, gamma):
        """Construct a rotation intended to map the third axis onto gamma.

        gamma must be a unit direction with three components. The rotation
        about gamma is not prescribed. In this implementation the axial
        branch returns the identity at both poles, and the nonaxial branch
        passes a column to a quaternion helper that expects a flat array.
        These cases limit use of this helper with standard NumPy inputs.
        """
        # Compute the rotation angle (theta) between e3 and gamma
        theta = math.acos(gamma[2])

        # Handle edge case where gamma is already aligned with e3
        if np.isclose(np.sin(theta), 0):
            return np.identity(3)  # No rotation needed

        # Compute the rotation axis (n) as a 3x1 matrix
        n = np.array([[-gamma[1] / np.sin(theta)],
                      [gamma[0] / np.sin(theta)],
                      [0]])

        # Construct the quaternion and compute the rotation matrix
        return self.r_from_quaternions(self.q_from_axis_angles(theta, n))

    def rotate_and_translate(self, object_vertices, R, o):
        """Map body points into the spatial frame by x = o + R @ X.

        Supply object_vertices with shape (3, N), a rotation R of shape (3, 3)
        and a flat origin o of shape (3,). The returned (3, N) array stores
        one transformed point per column.
        """
        # Reshape the translation into a 3x1 matrix if not already in that form
        o = np.array([[o[0], o[1], o[2]]]).T

        # Apply the rotation and translation to the object vertices
        return o + R @ object_vertices

    def cube_vertices(self, cube_dimensions):
        """Return the eight corners of a rectangular block in body coordinates.

        cube_dimensions contains edge lengths l, w, h along b1, b2, b3 and
        offsets xp, yp, zp from the reference corner to the body origin O'.
        Each omitted key defaults to 1.0. For a uniform block, the center
        of mass relative to O' is [l/2 - xp, w/2 - yp, h/2 - zp].

        The result [X, Y, Z] has shape (3, 8) when converted to an array.
        Vertices 0 through 3 form the lower face, and vertices 4 through 7
        are their counterparts on the upper face. The mesh animations rely
        on this ordering.
        """
        l, w, h = cube_dimensions.get('l',1.0), cube_dimensions.get('w',1.0), cube_dimensions.get('h',1.0)
        xp, yp, zp = cube_dimensions.get('xp',1.0), cube_dimensions.get('yp',1.0), cube_dimensions.get('zp',1.0)

        X = [-xp, -xp, l-xp, l-xp, -xp, -xp, l-xp, l-xp]
        Y = [-yp, w-yp, w-yp, -yp, -yp, w-yp, w-yp, -yp]
        Z = [-zp, -zp, -zp, -zp, h-zp, h-zp, h-zp, h-zp]

        return [X, Y, Z]

    # ------------------------------------------------------------------------
    # 2. Rigid-body dynamics and simulation
    # ------------------------------------------------------------------------

    def set_external_force_model(self, fn: Callable[..., tuple]) -> None:
        """Register a callback for the non-actuator loads on the body.

        Use fn(parameters, X) or fn(simulator, parameters, X). Return
        (tau_e, f_e) as two spatial three-component arrays, moment first.
        Compute moments about the body origin O', even when it moves.

        For example, a force f at the center of mass contributes the moment
        np.cross(X[0][0] @ parameters["CM"], f). With fixed_pivot=True,
        exclude the ideal support reaction. Use the stage state X supplied
        to the callback rather than the last saved state. Omit registration
        when the external loads vanish.
        """
        if not callable(fn):
            raise TypeError("externalForceModel must be callable")
        self.externalForceModel = fn

    def set_actuator(self, fn: Callable[..., tuple]) -> None:
        """Register a callback for additional actuator loads.

        Use fn(parameters, t, X, taue, fe), optionally preceded by the
        simulator instance. The last two inputs are the current external
        moment about O' and force in spatial axes. Return only the added
        (taua, fa), also in spatial axes, to avoid counting loads twice.

        The callback may run several times per step. Use t and X as supplied
        and leave the state and input loads unchanged. With no registered
        actuator the added load is zero.
        """
        if not callable(fn):
            raise TypeError("actuator must be callable")
        self.actuator = fn

    def rigid_body_system(self, parameters, t, X):
        """Evaluate the spatial Newton--Euler balance at a given state.

        Parameters
        ----------
        parameters : dict
            M is the mass; CM is the displacement from O' to the center of
            mass in body axes. II is the body inertia about O'. Set
            fixed_pivot=True only for an ideal stationary support at O'.
        t : float
            Stage time in seconds, passed to the actuator.
        X : list
            [[R, o], omega, p, Xc]. R maps body to spatial components.
            omega is spatial angular velocity; p is total linear momentum,
            not the velocity of O'. Xc is the auxiliary state.

        Returns
        -------
        list
            [speed, axis, doto, dp, dspi, dXc]. The spatial axis is zero
            at zero speed. dspi is the derivative of spatial angular
            momentum about O'. dXc is zero with the same shape as Xc.

        Notes
        -----
        For r = R @ CM, doto = p/M - cross(omega, r). The moment balance
        is dspi = tau + cross(p, doto), where tau includes actuator moments.
        An ideal pivot imposes doto = 0. Its reaction is included in dp
        and can be recovered as dp - fe - fa. It adds no moment about O'.
        """
        from inspect import signature
        import numpy as np

        def v3(value):
            value = np.asarray(value, dtype=float).reshape(3)
            if not np.isfinite(value).all():
                raise ValueError("Expected three finite components.")
            return value

        def load(callback, *args):
            if not callable(callback):
                return np.zeros(3), np.zeros(3)
            # Check the signature BEFORE calling. Never retry on an error
            # inside a callback (important for stateful controllers).
            sig = signature(callback)
            try:
                sig.bind(*args)
            except TypeError:
                args = (self, *args)
                sig.bind(*args)
            torque, force = callback(*args)
            return v3(torque), v3(force)

        M = float(parameters["M"])
        barX = v3(parameters["CM"])
        R = np.asarray(X[0][0], dtype=float)
        omega, p = v3(X[1]), v3(X[2])
        rCM = R @ barX

        taue, fe = load(getattr(self, "externalForceModel", None),
                        parameters, X)
        taua, fa = load(getattr(self, "actuator", None),
                        parameters, t, X, taue, fe)
        tau = taue + taua

        if parameters.get("fixed_pivot", False):
            # Ideal support: o is fixed but C generally accelerates.
            # Euler's equation about the pivot gives spatial acceleration.
            II = np.asarray(parameters["II"], dtype=float)
            Omega = R.T @ omega
            alpha = R @ np.linalg.solve(
                II, R.T @ tau - np.cross(Omega, II @ Omega)
            )
            doto = np.zeros(3)
            dp = M * (np.cross(alpha, rCM)
                      + np.cross(omega, np.cross(omega, rCM)))
        else:
            # p = M * (doto + omega x rCM). For barX = 0, doto = p/M.
            doto = p / M - np.cross(omega, rCM)
            dp = fe + fa

        # The transport term is zero for a fixed pivot or CM origin.
        dspi = tau + np.cross(p, doto)
        dXc = np.zeros_like(X[3], dtype=float)
        speed = float(np.linalg.norm(omega))
        axis = omega / speed if speed > 0 else np.zeros(3)
        return [speed, axis, doto, dp, dspi, dXc]

    def runga_kutta_method(self, dt, Tmax, parameters, ICs):
        """Integrate spatial momenta and orientation with fourth-order RKMK.

        Public state: [[R, o], omega, p, Xc]. All 3-vectors have shape (3,).
        Internal state: (a, o, p, spi, Xc), R_stage = exp(hat(a)) @ R_base.
        The increment a resets at each step. spi is always about O'.

        parameters["M"]  : positive mass.
        parameters["CM"] : body coordinates of C relative to O'.
        parameters["II"] : body inertia about O', NOT about C unless C = O'.
        parameters["fixed_pivot"] : optional bool, default False.

        For a moving O' use ICs[2] = M*(doto0 + cross(omega0, R0 @ CM)).
        For a fixed pivot, ICs[2] is superseded by the constrained momentum.
        The independent rotational momentum then uses the pivot inertia.

        Returns the trajectory including t=0. Sets self.trajectory,
        self.state and self.times. Takes floor(Tmax/dt) full steps.
        """
        import numpy as np

        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive.")
        if not np.isfinite(Tmax) or Tmax < 0:
            raise ValueError("Tmax must be finite and nonnegative.")

        M = float(parameters["M"])
        barX = np.asarray(parameters["CM"], dtype=float).reshape(3)
        II = np.asarray(parameters["II"], dtype=float)
        fixed = parameters.get("fixed_pivot", False)
        if not isinstance(fixed, (bool, np.bool_)):
            raise TypeError("fixed_pivot must be True or False.")
        if not np.isfinite(M) or M <= 0 or not np.isfinite(barX).all():
            raise ValueError("Supply a positive finite mass and finite CM.")
        if (II.shape != (3, 3) or not np.isfinite(II).all()
                or not np.allclose(II, II.T, rtol=1e-10, atol=1e-12)):
            raise ValueError("II must be a finite symmetric 3x3 matrix.")

        # Parallel-axis theorem. For a free origin the rotational part
        # about C is spi - rCM x p. For a pivot use spi directly.
        II_c = II - M * ((barX @ barX) * np.eye(3) - np.outer(barX, barX))
        inertia = II if fixed else II_c
        if np.linalg.eigvalsh(inertia)[0] <= 0:
            raise ValueError(
                "The required inertia must be positive definite. "
                "Check that II is about O' and CM is measured from O'."
            )
        invII = np.linalg.inv(inertia)

        # Copy public initial conditions; never overwrite the caller's ICs.
        R = np.array(ICs[0][0], dtype=float, copy=True)
        o = np.array(ICs[0][1], dtype=float, copy=True).reshape(3)
        omega = np.array(ICs[1], dtype=float, copy=True).reshape(3)
        Xc = np.array(ICs[3], dtype=float, copy=True)
        if (R.shape != (3, 3) or not np.isfinite(R).all()
                or not np.allclose(R.T @ R, np.eye(3), atol=1e-7, rtol=0)
                or np.linalg.det(R) <= 0):
            raise ValueError("The initial rotation must belong to SO(3).")

        rCM = R @ barX
        if fixed:
            p = M * np.cross(omega, rCM)
            spi = R @ II @ R.T @ omega
        else:
            p = np.array(ICs[2], dtype=float, copy=True).reshape(3)
            spi = R @ II_c @ R.T @ omega + np.cross(rCM, p)
        if not all(np.isfinite(v).all() for v in (o, omega, p, spi, Xc)):
            raise ValueError("The initial state must be finite.")

        self.state = [[R, o], omega, p, Xc]
        Xout = [self.state]
        N = int(np.floor(Tmax / dt + 1e-12))

        def advance(base, slope, step):
            return tuple(v + step * dv for v, dv in zip(base, slope))

        for k in range(N):
            t = k * dt
            # Use the same base orientation for all four stages.
            y0 = (np.zeros(3), o, p, spi, Xc)
            k1 = self._rk4_function(t, y0, R, parameters, invII)
            y2 = advance(y0, k1, dt / 2)
            k2 = self._rk4_function(t + dt / 2, y2, R, parameters, invII)
            y3 = advance(y0, k2, dt / 2)
            k3 = self._rk4_function(t + dt / 2, y3, R, parameters, invII)
            y4 = advance(y0, k3, dt)
            k4 = self._rk4_function(t + dt, y4, R, parameters, invII)

            rate = tuple((d1 + 2*d2 + 2*d3 + d4) / 6
                         for d1, d2, d3, d4 in zip(k1, k2, k3, k4))
            a, o, p, spi, Xc = advance(y0, rate, dt)

            # Reconstruct the public state at the end of the step.
            R = self.exp_map(a) @ R
            rCM = R @ barX
            spin = spi if fixed else spi - np.cross(rCM, p)
            omega = R @ invII @ R.T @ spin
            if fixed:
                # Enforce the velocity constraint algebraically, without drift.
                p = M * np.cross(omega, rCM)

            self.state = [[R, o], omega, p, Xc]
            Xout.append(self.state)

        self.times = dt * np.arange(N + 1)
        self.trajectory = Xout
        return Xout

    def _rk4_function(self, tk, yk, R_base, parameters, invII):
        """Return (da, doto, dp, dspi, dXc) at one RKMK stage.

        yk = (a, o, p, spi, Xc), with spi the spatial angular momentum about
        O'. The local increment a acts on the left of the step's starting
        orientation R_base. The stage state is reconstructed before the load
        callbacks are evaluated at tk.

        invII is the inverse center-of-mass inertia for a moving origin,
        or the inverse inertia about O' for a fixed pivot. The fixed-pivot
        branch reconstructs p from the center-of-mass velocity.
        """
        import numpy as np

        a, o, p, spi, Xc = yk
        fixed = parameters.get("fixed_pivot", False)
        R_stage = self.exp_map(a) @ R_base
        rCM = R_stage @ np.asarray(parameters["CM"], dtype=float).reshape(3)
        spin = spi if fixed else spi - np.cross(rCM, p)
        omega_stage = R_stage @ invII @ R_stage.T @ spin
        if fixed:
            # Force and controller callbacks must see the actual momentum.
            p = float(parameters["M"]) * np.cross(omega_stage, rCM)

        X_stage = [[R_stage, o], omega_stage, p, Xc]
        _, _, doto, dp, dspi, dXc = self.rigid_body_system(
            parameters, tk, X_stage
        )

        # Inverse differential of exp for R = exp(hat(a)) @ R_base,
        # truncated to the order needed for fourth-order accuracy.
        a_cross_omega = np.cross(a, omega_stage)
        da = (omega_stage - 0.5 * a_cross_omega
              + np.cross(a, a_cross_omega) / 12.0)

        return (da, np.asarray(doto, dtype=float).reshape(3),
                np.asarray(dp, dtype=float).reshape(3),
                np.asarray(dspi, dtype=float).reshape(3),
                np.asarray(dXc, dtype=float))

    def simulating_a_cube(self, dt, Tmax, cubeDimensions, parameters,ICs):
        """Integrate the block motion and return poses for flat shading.

        dt and Tmax are in seconds. cubeDimensions specifies the block
        geometry; parameters and ICs follow the spatial momentum convention.
        Calls runga_kutta_method and saves the state history on this
        instance for animated_cube_with_momentum.

        The result starts with [R0 @ vertices] without the translation o0,
        followed by [o[:, None] + R @ vertices] for each returned state,
        including the initial state. For animated_cube_with_momentum use
        the state history, not this list of transformed vertices.
        """
        XX=self.cube_vertices(cubeDimensions);

        #Xs=self.eulers_method(dt,Tmax,parameters,ICs);
        Xs=self.runga_kutta_method(dt,Tmax,parameters,ICs);
        ICR=ICs[0][0];
        XX0=ICR @ XX;

        rotatedVertices=[[XX0]]
        for X in Xs:
        #print(X[0])
            R=X[0][0];
            o=X[0][1];
            XXi=self.rotate_and_translate(XX,R,o);
            XX0=XXi;
            rotatedVertices+=[[XX0]];
        return rotatedVertices

    # ------------------------------------------------------------------------
    # 3. Rigid-body animations and momentum plots
    # ------------------------------------------------------------------------

    def add_orth_norm_frame(self, fig, o, R, axis_range, axis_color):
        """Add three unit axes to a Plotly 3D figure and return that figure.

        The shafts start at the spatial position o and follow the columns
        of R. axis_color applies to all three. Supply axis_range as three
        [min, max] pairs in spatial coordinate order. The method changes
        the scene ranges and hides the legend in the supplied figure.
        """
        # Define the e-frame axis for the x, y, and z axes
        e = [np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])]

        # Apply the rotation matrix R to each e-frame axis to compute the rotated b-frame axes
        b = [R @ ei for ei in e]

        # Add each axis as a line starting at origin `o` and extending in the rotated direction
        for bi in b:
            fig.add_trace(go.Scatter3d(
                x=[o[0], o[0] + bi[0]],  # Line along the rotated axis
                y=[o[1], o[1] + bi[1]],
                z=[o[2], o[2] + bi[2]],
                hoverinfo='x+y+z',  # Tooltip displays the 3D coordinates
                mode='lines',  # Display as lines
                line=dict(width=8, color=axis_color)  # Line styling
            ))

        # Update the layout to fix the axis ranges and maintain aspect ratio
        fig.update_layout(
            showlegend=False,  # Hide legend
            scene=dict(
                xaxis=dict(range=axis_range[0], autorange=False),
                yaxis=dict(range=axis_range[1], autorange=False),
                zaxis=dict(range=axis_range[2], autorange=False),
                aspectratio=dict(x=1, y=1, z=1)  # Keep the aspect ratio uniform
            )
        )
        return fig

    def animated_cube_with_momentum(
        self,
        cubeDimensions,
        parameters,
        figTitle="Rigid-body motion",
        *,
        states=None,
        duration=20,
        stride=2,
        show_trails=True,
        trail_stride=20,
        arrow_length=None,
        angular_velocity_arrow_length=None,
        body_opacity=1.0,
        show_body_frame=True,
        width=1100,
        height=650,
        show=True,
    ):
        """Animate the block, angular velocity and angular momentum about O'.

        The spatial view shows the moving block, omega and pi. The body
        view shows the stationary block, Omega and Pi. The arrows represent
        the same two physical quantities in different coordinates. Click a
        legend entry to toggle its arrow, label and trail together.

        Parameters
        ----------
        cubeDimensions : dict
            Geometry accepted by cube_vertices. Use the same origin O'
            for the geometry, CM, II, position o and angular momentum.
        parameters : dict
            II is the positive-definite 3 x 3 body inertia about O'.
            CM is the position of the center of mass relative to O' in
            body axes. Omitting CM assumes a center-of-mass origin.
            For an offset moving origin also provide positive mass M.
            Set fixed_pivot=True for an ideal stationary pivot at O'.
        figTitle : str
            Title above both panels.
        states : sequence, optional
            Defaults to self.trajectory. Each entry is [[R, o], omega, p, Xc].
            R maps body to spatial components, omega is spatial angular
            velocity, and p is total spatial linear momentum, not doto.
            The animation reads p only for an offset moving origin.
        duration : float
            Playback time in milliseconds per displayed frame.
        stride, trail_stride : int
            Save every stride-th state as a frame and every trail_stride-th
            state as a trail sample. Include the final frame and current tip.
        show_trails, show_body_frame : bool
            Draw accumulated tip paths and body axes, respectively.
        arrow_length, angular_velocity_arrow_length : float, optional
            Lengths for the largest momentum and angular speed. Defaults
            are 1.5 and 1.15 times the largest edge length. Each quantity
            uses the same scale in both views throughout playback.
        body_opacity : float
            Block opacity in [0, 1].
        width, height : int
            Figure dimensions in pixels.
        show : bool
            Display the figure immediately if True.

        Returns
        -------
        plotly.graph_objects.Figure
            The animation. No equations of motion are integrated.

        Notes
        -----
        For each sample, Omega = R.T @ omega and pi = R @ Pi. For a
        moving origin with displacement CM to the center of mass C,

            II_c = II - M * ((CM @ CM) * eye(3) - outer(CM, CM))
            Pi   = II_c @ Omega + cross(CM, R.T @ p).

        Equivalently, Pi = II @ Omega + M * cross(CM, R.T @ doto).
        For CM = 0 or a fixed pivot (doto = 0), Pi = II @ Omega.
        The spatial arrow bases move with o, so their displayed tip paths
        include translation. The linear momentum itself is not plotted.
        """
        import numpy as np
        import plotly.graph_objects as go

        # ------------------------------------------------------------
        # Validate inputs
        # ------------------------------------------------------------
        if states is None:
            states = getattr(self, "trajectory", None)

        if states is None or len(states) == 0:
            raise ValueError(
                "Run simulating_a_cube or runga_kutta_method first, "
                "or provide states explicitly."
            )

        for name, value in (("stride", stride), ("trail_stride", trail_stride)):
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")

        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("duration must be positive and finite.")

        if not np.isfinite(body_opacity) or not 0 <= body_opacity <= 1:
            raise ValueError("body_opacity must lie between zero and one.")

        II = np.asarray(parameters["II"], dtype=float)
        if II.shape != (3, 3) or not np.all(np.isfinite(II)):
            raise ValueError("parameters['II'] must be a finite 3x3 matrix.")
        if not np.allclose(II, II.T, rtol=1e-10, atol=1e-12):
            raise ValueError("The inertia tensor must be symmetric.")
        if np.any(np.linalg.eigvalsh(II) <= 0):
            raise ValueError("The inertia tensor must be positive definite.")

        vertices_body = np.asarray(
            self.cube_vertices(cubeDimensions), dtype=float
        )
        if (
            vertices_body.shape != (3, 8)
            or not np.all(np.isfinite(vertices_body))
        ):
            raise ValueError("cube_vertices must return a finite (3, 8) array.")

        dimensions = np.ptp(vertices_body, axis=1)
        if np.any(dimensions <= 0):
            raise ValueError("All block dimensions must be positive.")

        block_size = float(np.max(dimensions))

        if arrow_length is None:
            arrow_length = 1.5 * block_size
        if angular_velocity_arrow_length is None:
            angular_velocity_arrow_length = 1.15 * block_size

        for name, value in (
            ("arrow_length", arrow_length),
            ("angular_velocity_arrow_length", angular_velocity_arrow_length),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")

        # ------------------------------------------------------------
        # Reconstruct histories
        # ------------------------------------------------------------
        rotations, origins, velocities = [], [], []

        for X in states:
            R = np.asarray(X[0][0], dtype=float).reshape(3, 3)
            o = np.asarray(X[0][1], dtype=float).reshape(3)
            omega = np.asarray(X[1], dtype=float).reshape(3)

            if not all(np.all(np.isfinite(a)) for a in (R, o, omega)):
                raise ValueError("The state history contains nonfinite values.")

            rotations.append(R)
            origins.append(o)
            velocities.append(omega)

        rotations = np.asarray(rotations)
        origins = np.asarray(origins)
        omega_history = np.asarray(velocities)

        Omega_history = np.einsum("nji,nj->ni", rotations, omega_history)
        # The stored inertia is about O', not necessarily the center C.
        barX = np.asarray(parameters.get("CM", np.zeros(3)), dtype=float).reshape(3)
        if not np.isfinite(barX).all():
            raise ValueError("CM must contain three finite body coordinates.")
        fixed = parameters.get("fixed_pivot", False)
        if not isinstance(fixed, (bool, np.bool_)):
            raise TypeError("fixed_pivot must be True or False.")

        if fixed or not np.any(barX):
            # For a stationary pivot or a CM origin there is no transport term.
            Pi_history = Omega_history @ II.T
        else:
            # For a moving O', add the moment of total linear momentum
            # about O' to the rotational angular momentum about C.
            if "M" not in parameters:
                raise ValueError("A moving offset origin requires parameters['M'].")
            M = float(parameters["M"])
            if not np.isfinite(M) or M <= 0:
                raise ValueError("M must be finite and positive.")
            II_c = II - M * ((barX @ barX) * np.eye(3) - np.outer(barX, barX))
            if np.linalg.eigvalsh(II_c)[0] <= 0:
                raise ValueError(
                    "Inertia about the center of mass must be positive definite. "
                    "Supply II about O' and CM measured from O'."
                )

            try:
                p_history = np.stack([
                    np.asarray(X[2], dtype=float).reshape(3) for X in states
                ])
            except (IndexError, TypeError, ValueError) as exc:
                raise ValueError(
                    "A moving offset origin requires spatial linear momentum "
                    "p = X[2] with three components at every sample."
                ) from exc
            if not np.isfinite(p_history).all():
                raise ValueError("Spatial linear momentum contains nonfinite values.")
            P_history = np.einsum("nji,nj->ni", rotations, p_history)
            Pi_history = Omega_history @ II_c.T + np.cross(barX, P_history)

        # Spatial components of the same angular momentum about O'.
        pi_history = np.einsum("nij,nj->ni", rotations, Pi_history)

        def maximum_norm(*histories):
            return max(
                float(np.max(np.linalg.norm(a, axis=1)))
                for a in histories
            )

        hmax = maximum_norm(pi_history, Pi_history)
        wmax = maximum_norm(omega_history, Omega_history)

        momentum_scale = arrow_length / hmax if hmax > 0 else 0.0
        velocity_scale = (
            angular_velocity_arrow_length / wmax if wmax > 0 else 0.0
        )

        zero_origins = np.zeros_like(origins)

        specifications = [
            dict(
                key="pi", label="π", name="π — spatial angular momentum",
                scene="scene", origins=origins,
                values=pi_history, scale=momentum_scale,
                units="kg·m²/s", color="#202020", dash="solid",
            ),
            dict(
                key="omega", label="ω", name="ω — spatial angular velocity",
                scene="scene", origins=origins,
                values=omega_history, scale=velocity_scale,
                units="rad/s", color="#0057B8", dash="solid",
            ),
            dict(
                key="Pi", label="Π", name="Π — body angular momentum",
                scene="scene2", origins=zero_origins,
                values=Pi_history, scale=momentum_scale,
                units="kg·m²/s", color="#C2185B", dash="dash",
            ),
            dict(
                key="Omega", label="Ω", name="Ω — body angular velocity",
                scene="scene2", origins=zero_origins,
                values=Omega_history, scale=velocity_scale,
                units="rad/s", color="#00875A", dash="dash",
            ),
        ]

        for spec in specifications:
            spec["tips"] = (
                spec["origins"] + spec["scale"] * spec["values"]
            )

        indices = list(range(0, len(states), stride))
        if indices[-1] != len(states) - 1:
            indices.append(len(states) - 1)

        # ------------------------------------------------------------
        # Block appearance
        # ------------------------------------------------------------
        triangle_i = [7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2]
        triangle_j = [3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3]
        triangle_k = [0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6]

        colors = [
            "#339AF0",  # Blue   — −b₂
            "#F06595",  # Pink   — −b₃
            "#845EF7",  # Violet — +b₃
            "#FCC419",  # Yellow — +b₂
            "#20C997",  # Teal   — −b₁
            "#FF922B",  # Orange — +b₁
        ]
        triangle_colors = [c for c in colors for _ in range(2)]

        # Extend body axes beyond the corresponding block faces.
        axis_negative = (
            np.minimum(vertices_body.min(axis=1), 0.0) - 0.12 * block_size
        )
        axis_positive = (
            np.maximum(vertices_body.max(axis=1), 0.0) + 0.22 * block_size
        )

        def xyz(points):
            points = np.asarray(points)
            return dict(x=points[:, 0], y=points[:, 1], z=points[:, 2])

        # ------------------------------------------------------------
        # Construct full initial traces or geometry-only updates
        # ------------------------------------------------------------
        def build_traces(index, initial=False):
            result = []

            def add(trace_type, geometry, **style):
                # Frames never set visibility or overwrite legend styles.
                result.append(
                    trace_type(**geometry, **(style if initial else {}))
                )

            for scene in ("scene", "scene2"):
                if scene == "scene":
                    R = rotations[index]
                    o = origins[index]
                    vertices = o[:, None] + R @ vertices_body
                else:
                    R = np.eye(3)
                    o = np.zeros(3)
                    vertices = vertices_body

                add(
                    go.Mesh3d,
                    xyz(vertices.T),
                    scene=scene,
                    i=triangle_i, j=triangle_j, k=triangle_k,
                    facecolor=triangle_colors,
                    flatshading=True,
                    opacity=body_opacity,
                    lighting=dict(
                        ambient=0.7, diffuse=0.7,
                        specular=0.1, roughness=0.9,
                    ),
                    name="Block",
                    showlegend=False,
                    hoverinfo="skip",
                )

                if show_body_frame:
                    for j in range(3):
                        # Thin outlined axes with open arrowheads.
                        direction = R[:, j]
                        perpendicular = R[:, (j + 1) % 3]
                        start = o + axis_negative[j] * direction
                        tip = o + axis_positive[j] * direction

                        head_length = 0.08 * block_size
                        wing1 = (
                            tip - head_length * direction
                            + 0.4 * head_length * perpendicular
                        )
                        wing2 = (
                            tip - head_length * direction
                            - 0.4 * head_length * perpendicular
                        )

                        points = np.vstack([
                            start, tip,
                            [np.nan, np.nan, np.nan],
                            wing1, tip, wing2,
                        ])

                        add(
                            go.Scatter3d,
                            xyz(points),
                            scene=scene,
                            mode="lines",
                            line=dict(color="#555555", width=2),
                            showlegend=False,
                            hoverinfo="skip",
                        )

                        label_position = tip + 0.06 * block_size * direction
                        add(
                            go.Scatter3d,
                            dict(
                                **xyz(label_position[None, :]),
                                text=[("b₁", "b₂", "b₃")[j]],
                            ),
                            scene=scene,
                            mode="text",
                            textfont=dict(size=13, color="#444444"),
                            showlegend=False,
                            hoverinfo="skip",
                        )

            for spec in specifications:
                origin = spec["origins"][index]
                value = spec["values"][index]
                displacement = spec["scale"] * value
                magnitude = float(np.linalg.norm(value))

                tip = origin + displacement
                head_base = origin + 0.82 * displacement
                head = tip - head_base
                head_length = float(np.linalg.norm(head))

                common = dict(
                    scene=spec["scene"],
                    legendgroup=spec["key"],
                )

                add(
                    go.Scatter3d,
                    dict(
                        **xyz(np.vstack([origin, head_base])),
                        hovertemplate=(
                            f"{spec['name']}<br>"
                            f"Components: [{value[0]:.4g}, "
                            f"{value[1]:.4g}, {value[2]:.4g}]<br>"
                            f"Magnitude: {magnitude:.5g} {spec['units']}"
                            "<extra></extra>"
                        ),
                    ),
                    **common,
                    mode="lines",
                    line=dict(
                        color=spec["color"], width=7, dash=spec["dash"]
                    ),
                    name=spec["name"],
                    showlegend=True,
                )

                if head_length > 0:
                    direction = head / head_length
                    cone_geometry = dict(
                        **xyz(tip[None, :]),
                        u=[direction[0]],
                        v=[direction[1]],
                        w=[direction[2]],
                        sizeref=head_length,
                    )
                else:
                    cone_geometry = dict(
                        x=[], y=[], z=[], u=[], v=[], w=[], sizeref=1.0
                    )

                add(
                    go.Cone,
                    cone_geometry,
                    **common,
                    anchor="tip",
                    sizemode="absolute",
                    colorscale=[
                        [0, spec["color"]], [1, spec["color"]]
                    ],
                    showscale=False,
                    showlegend=False,
                    hoverinfo="skip",
                )

                label_position = origin + 1.07 * displacement
                add(
                    go.Scatter3d,
                    dict(
                        **xyz(label_position[None, :]),
                        text=[spec["label"] if magnitude > 0 else ""],
                    ),
                    **common,
                    mode="text",
                    textfont=dict(
                        color=spec["color"],
                        size=18,
                        family="DejaVu Sans, Arial, sans-serif",
                    ),
                    showlegend=False,
                    hoverinfo="skip",
                )

                if show_trails:
                    samples = np.arange(0, index + 1, trail_stride)
                    if samples[-1] != index:
                        samples = np.append(samples, index)

                    add(
                        go.Scatter3d,
                        xyz(spec["tips"][samples]),
                        **common,
                        mode="lines",
                        line=dict(
                            color=spec["color"], width=3, dash=spec["dash"]
                        ),
                        showlegend=False,
                        hoverinfo="skip",
                    )

            return result

        initial_traces = build_traces(0, initial=True)

        fig = go.Figure(
            data=initial_traces,
            frames=[
                go.Frame(
                    name=str(index),
                    data=build_traces(index),
                    traces=list(range(len(initial_traces))),
                )
                for index in indices
            ],
        )

        # ------------------------------------------------------------
        # Fixed ranges, with matching scale in both panels
        # ------------------------------------------------------------
        bounds = {
            "scene": [origins],
            "scene2": [vertices_body.T, np.zeros((1, 3))],
        }

        for spec in specifications:
            bounds[spec["scene"]].extend([
                spec["tips"],
                spec["origins"] + 1.12 * spec["scale"] * spec["values"],
            ])

        local_axis_points = []
        if show_body_frame:
            for j in range(3):
                unit = np.eye(3)[:, j]
                local_axis_points.extend([
                    axis_negative[j] * unit,
                    (axis_positive[j] + 0.06 * block_size) * unit,
                ])
            local_axis_points = np.asarray(local_axis_points)
            bounds["scene2"].append(local_axis_points)

        for index in indices:
            R, o = rotations[index], origins[index]
            bounds["scene"].append((o[:, None] + R @ vertices_body).T)

            if show_body_frame:
                bounds["scene"].append(
                    o + local_axis_points @ R.T
                )

        centers = {}
        half_width = 0.58 * block_size

        for scene, sets in bounds.items():
            points = np.concatenate(sets, axis=0)
            lower, upper = points.min(axis=0), points.max(axis=0)
            centers[scene] = 0.5 * (lower + upper)
            half_width = max(
                half_width, 0.58 * float(np.max(upper - lower))
            )

        def scene_layout(scene, domain, labels):
            center = centers[scene]
            return dict(
                domain=dict(x=domain, y=[0, 1]),
                **{
                    axis: dict(
                        title=label,
                        range=[
                            center[j] - half_width,
                            center[j] + half_width,
                        ],
                        autorange=False,
                    )
                    for j, (axis, label) in enumerate(zip(
                        ("xaxis", "yaxis", "zaxis"), labels
                    ))
                },
                aspectmode="cube",
                camera=dict(eye=dict(x=1.6, y=1.6, z=1.1)),
                uirevision=f"keep-{scene}-camera",
            )

        # ------------------------------------------------------------
        # Fixed-size legend and playback controls outside the scenes
        # ------------------------------------------------------------
        fig.update_layout(
            title=dict(text=figTitle, x=0.5),
            width=width,
            height=height,
            autosize=False,
            scene=scene_layout(
                "scene", [0.0, 0.48], ("e₁", "e₂", "e₃")
            ),
            scene2=scene_layout(
                "scene2", [0.52, 1.0], ("b₁", "b₂", "b₃")
            ),
            font=dict(
                family="DejaVu Sans, Arial, sans-serif",
                size=13,
            ),
            annotations=[
                dict(
                    text="Spatial frame e",
                    x=0.24, y=1.04,
                    xref="paper", yref="paper",
                    showarrow=False,
                    xanchor="center",
                    font=dict(size=16),
                ),
                dict(
                    text="Body frame b",
                    x=0.76, y=1.04,
                    xref="paper", yref="paper",
                    showarrow=False,
                    xanchor="center",
                    font=dict(size=16),
                ),
            ],
            legend=dict(
                title=dict(text="Click to show/hide"),
                orientation="h",
                x=0.5,
                xanchor="center",
                y=-0.08,
                yanchor="top",
                font=dict(size=13),
                itemsizing="constant",
                groupclick="togglegroup",
                itemclick="toggle",
                itemdoubleclick=False,
                uirevision="keep-visibility",
            ),
            margin=dict(l=20, r=20, t=100, b=150, autoexpand=False),
            updatemenus=[dict(
                type="buttons",
                direction="left",
                x=0.5,
                xanchor="center",
                y=-0.25,
                yanchor="top",
                font=dict(size=13),
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[None, {
                            "frame": {"duration": duration, "redraw": True},
                            "transition": {"duration": 0},
                            "fromcurrent": True,
                            "mode": "immediate",
                        }],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[[None], {
                            "frame": {"duration": 0, "redraw": False},
                            "transition": {"duration": 0},
                            "mode": "immediate",
                        }],
                    ),
                    dict(
                        label="Reset",
                        method="animate",
                        args=[["0"], {
                            "frame": {"duration": 0, "redraw": True},
                            "transition": {"duration": 0},
                            "mode": "immediate",
                        }],
                    ),
                ],
            )],
        )

        if show:
            fig.show(config={"responsive": False, "scrollZoom": True})

        return fig

    def animated_cube_flat_shading(self, cubeVertices, figTitle):
        """Show a colored block from precomputed spatial vertex positions.

        cubeVertices is a sequence of [vertices] poses, where vertices has
        shape (3, 8), as returned by simulating_a_cube. figTitle sets the
        title. All three axes use the interval [-5, 5]. This method displays
        and returns a Plotly figure without reconstructing the momenta.
        """
        # Each consecutive pair of triangles forms one rectangular face.
        i = [7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2]
        j = [3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3]
        k = [0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6]

        pastel_colors = [
            "#339AF0",  # Blue   — wide face (−b₂)
            "#F06595",  # Pink   — bottom    (−b₃)
            "#845EF7",  # Violet — top       (+b₃)
            "#FCC419",  # Yellow — wide face (+b₂)
            "#20C997",  # Teal   — end       (−b₁)
            "#FF922B",  # Orange — end       (+b₁)
        ]
        triangle_colors = [
            color for color in pastel_colors for _ in range(2)
        ]

        def make_mesh(pose):
            return go.Mesh3d(
                x=pose[0][0],
                y=pose[0][1],
                z=pose[0][2],
                i=i,
                j=j,
                k=k,
                facecolor=triangle_colors,
                flatshading=True,
                opacity=1.0,
                lighting=dict(
                    ambient=0.7,
                    diffuse=0.7,
                    specular=0.1,
                    roughness=0.9,
                ),
                name="Rigid body",
                showscale=False,
            )

        fig = go.Figure(
            data=[make_mesh(cubeVertices[0])],
            frames=[
                go.Frame(
                    data=[make_mesh(pose)],
                    traces=[0],
                    name=str(index),
                )
                for index, pose in enumerate(cubeVertices)
            ],
        )

        duration = 10
        fig.update_layout(
            title=figTitle,
            width=600,
            height=600,
            scene=dict(
                xaxis=dict(range=[-5.0, 5.0], autorange=False),
                yaxis=dict(range=[-5.0, 5.0], autorange=False),
                zaxis=dict(range=[-5.0, 5.0], autorange=False),
                aspectmode="cube",
            ),
            updatemenus=[
                dict(
                    type="buttons",
                    buttons=[
                        dict(
                            label="Play",
                            method="animate",
                            args=[
                                None,
                                {
                                    "frame": {
                                        "duration": duration,
                                        "redraw": True,
                                    },
                                    "mode": "immediate",
                                    "fromcurrent": True,
                                    "transition": {"duration": 0},
                                },
                            ],
                        ),
                        dict(
                            label="Pause",
                            method="animate",
                            args=[
                                [None],
                                {
                                    "frame": {"duration": 0, "redraw": False},
                                    "mode": "immediate",
                                    "transition": {"duration": 0},
                                },
                            ],
                        ),
                    ],
                )
            ],
        )

        fig.show()
        return fig

    def animate_body_spatial_angular_velocity_momentum(
        self,
        time,
        R,
        body_vectors,
        *,
        spatial_names=None,
        units=None,
        colors=None,
        t_start=None,
        t_end=None,
        animation_step=0.05,
        trail_step=0.10,
        trail_memory=3.0,
        show_trails=True,
        show_coordinate_frames=True,
        coordinate_frame_scale=0.70,
        frame_duration=40,
        axis_extent=None,
        title="Spatial and body representations",
        height=750,
        show=True,
    ):
        """
        Compare supplied body components with their spatial representations.

        This method only changes coordinates. Supply Pi about the desired
        point before calling; no inertia or momentum calculation is made.

        Left panel
        ----------
        Spatial components v_e = R @ v_b, with a fixed inertial frame e
        and a rotating body frame b.

        Right panel
        -----------
        Body components v_b, with a fixed coordinate frame b.

        Parameters
        ----------
        time : (N,) array
            Strictly increasing simulation times, in seconds.
        R : (N, 3, 3) array or (3, 3) array
            Body-to-spatial rotation matrices. A single matrix is treated
            as constant. Supply valid rotation matrices.
        body_vectors : dict[str, (N, 3) array]
            Body-component histories, for example:
                {"Ω": Omega_body, "Π": Pi_body}
        spatial_names : dict, optional
            Corresponding spatial labels. Defaults include Ω → ω, Π → π.
        units : dict, optional
            Units indexed by body label.
        colors : dict, optional
            Each entry is a pair: (spatial_color, body_color).
        t_start, t_end : float, optional
            Displayed simulation interval.
        animation_step : float
            Requested sampling interval between animation frames,
            in simulation seconds. Existing samples are used.
        trail_step : float
            Requested sampling interval for trail points, in seconds.
        trail_memory : float or None
            Retain this many simulation seconds of trail.
            None retains all history from the selected start time.
            Older points disappear rather than gradually fading.
        show_trails : bool
            Display growing tip paths.
        show_coordinate_frames : bool
            Display coordinate-frame arrows.
        coordinate_frame_scale : float
            Coordinate-axis length as a fraction of axis_extent.
            Must lie strictly between zero and one.
        frame_duration : float
            Playback milliseconds per displayed frame.
        axis_extent : float, optional
            Common plotting limits [-axis_extent, axis_extent].
        title : str
            Figure title.
        height : int
            Figure height in pixels.
        show : bool
            Display immediately.

        Returns
        -------
        fig : plotly.graph_objects.Figure
        spatial_vectors : dict[str, (N, 3) array]
            Spatial histories, indexed by the original body labels.

        Notes
        -----
        Arrows originate at the coordinate origin of each panel.
        Different physical quantities share numerical plotting axes;
        angular velocity and angular momentum have different units.

        Coarser animation_step/trail_step and shorter trail_memory
        reduce animation size and RAM use.
        """

        # --------------------------------------------------------
        # Validate inputs
        # --------------------------------------------------------
        time = np.asarray(time, dtype=float)

        if (
            time.ndim != 1
            or time.size == 0
            or not np.all(np.isfinite(time))
            or np.any(np.diff(time) <= 0)
        ):
            raise ValueError("time must be finite and strictly increasing.")

        n = len(time)
        R = np.asarray(R, dtype=float)

        if R.shape == (3, 3):
            R = np.broadcast_to(R, (n, 3, 3))

        if R.shape != (n, 3, 3) or not np.all(np.isfinite(R)):
            raise ValueError("R must have shape (N, 3, 3) or (3, 3).")

        if not body_vectors:
            raise ValueError("Provide at least one body-component history.")

        body = {}
        for name, values in body_vectors.items():
            values = np.asarray(values, dtype=float)

            if values.shape != (n, 3) or not np.all(np.isfinite(values)):
                raise ValueError(f"{name!r} must be a finite (N, 3) array.")

            body[name] = values

        for value, name in [
            (animation_step, "animation_step"),
            (trail_step, "trail_step"),
        ]:
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive.")

        if trail_memory is not None:
            if not np.isfinite(trail_memory) or trail_memory <= 0:
                raise ValueError("trail_memory must be positive or None.")

        if not np.isfinite(frame_duration) or frame_duration < 0:
            raise ValueError("frame_duration must be nonnegative.")

        if not 0 < coordinate_frame_scale < 1:
            raise ValueError("coordinate_frame_scale must lie between 0 and 1.")

        # --------------------------------------------------------
        # Spatial representations
        # --------------------------------------------------------
        spatial = {
            name: np.einsum("nij,nj->ni", R, values)
            for name, values in body.items()
        }

        names = {"Ω": "ω", "Π": "π"}
        if spatial_names:
            names.update(spatial_names)

        units = {} if units is None else units
        colors = {} if colors is None else colors

        palette = [
            ("#1565C0", "#00897B"),
            ("#222222", "#D81B60"),
            ("#E65100", "#7B1FA2"),
            ("#5D4037", "#455A64"),
        ]

        # --------------------------------------------------------
        # Selected interval and sampling
        # --------------------------------------------------------
        start = time[0] if t_start is None else float(t_start)
        end = time[-1] if t_end is None else float(t_end)

        selected = np.flatnonzero((time >= start) & (time <= end))

        if selected.size == 0:
            raise ValueError("The selected interval contains no samples.")

        first, last = selected[0], selected[-1]

        def sampled_indices(step):
            targets = np.arange(time[first], time[last], step)
            indices = np.searchsorted(time, targets)

            return np.unique(
                np.clip(np.r_[first, indices, last], first, last)
            )

        frame_indices = sampled_indices(animation_step)
        trail_indices = sampled_indices(trail_step)

        if axis_extent is None:
            maximum = max(
                np.max(np.abs(values[first:last + 1]))
                for values in list(body.values()) + list(spatial.values())
            )
            extent = max(1.15 * float(maximum), 1e-3)
        else:
            extent = float(axis_extent)
            if not np.isfinite(extent) or extent <= 0:
                raise ValueError("axis_extent must be positive.")

        head_size = 0.10 * extent

        datasets = []
        for j, (name, values) in enumerate(body.items()):
            spatial_color, body_color = colors.get(
                name, palette[j % len(palette)]
            )
            spatial_label = names.get(name, f"R·{name}")

            datasets.extend([
                (
                    spatial[name], f"{spatial_label} — spatial",
                    spatial_color, units.get(name, ""), 1
                ),
                (
                    values, f"{name} — body",
                    body_color, units.get(name, ""), 2
                ),
            ])

        # --------------------------------------------------------
        # Vector shafts, arrowheads, and trails
        # --------------------------------------------------------
        def vector_traces(k, initial=False):
            if show_trails:
                oldest = (
                    time[first]
                    if trail_memory is None
                    else max(time[first], time[k] - trail_memory)
                )

                indices = trail_indices[
                    (trail_indices <= k)
                    & (time[trail_indices] >= oldest)
                ]
                indices = np.unique(np.append(indices, k))
            else:
                indices = np.array([], dtype=int)

            traces = []

            for values, name, color, unit, column in datasets:
                tip = values[k]
                magnitude = np.linalg.norm(tip)

                shaft = go.Scatter3d(
                    x=[0.0, tip[0]],
                    y=[0.0, tip[1]],
                    z=[0.0, tip[2]],
                )

                if magnitude > 1e-12:
                    direction = tip / magnitude

                    head = go.Cone(
                        x=[tip[0]], y=[tip[1]], z=[tip[2]],
                        u=[direction[0]],
                        v=[direction[1]],
                        w=[direction[2]],
                        sizeref=min(head_size, 0.3 * magnitude),
                    )
                else:
                    head = go.Cone(
                        x=[], y=[], z=[], u=[], v=[], w=[],
                        sizeref=head_size,
                    )

                path = values[indices]
                trail = go.Scatter3d(
                    x=path[:, 0],
                    y=path[:, 1],
                    z=path[:, 2],
                )

                if initial:
                    shaft.update(
                        mode="lines",
                        line=dict(color=color, width=7),
                        name=name,
                        legendgroup=name,
                        showlegend=True,
                        hoverinfo="skip",
                    )

                    head.update(
                        anchor="tip",
                        sizemode="absolute",
                        colorscale=[[0, color], [1, color]],
                        showscale=False,
                        showlegend=False,
                        legendgroup=name,
                        hovertemplate=(
                            f"{name}<br>"
                            "1: %{x:.4f}<br>"
                            "2: %{y:.4f}<br>"
                            "3: %{z:.4f}<br>"
                            f"{unit}<extra></extra>"
                        ),
                    )

                    trail.update(
                        mode="lines",
                        line=dict(color=color, width=3),
                        opacity=0.65,
                        legendgroup=name,
                        showlegend=False,
                        hoverinfo="skip",
                    )

                traces.extend([shaft, head, trail])

            return traces

        # --------------------------------------------------------
        # Coordinate-frame arrows
        # --------------------------------------------------------
        frame_length = coordinate_frame_scale * extent
        frame_head_size = 0.055 * extent

        e_color = "#68737D"
        b_color = "#C07800"

        def coordinate_traces(basis, symbol, color, initial=False):
            traces = []

            for j, subscript in enumerate(["₁", "₂", "₃"]):
                direction = basis[:, j]
                tip = frame_length * direction

                shaft = go.Scatter3d(
                    x=[0.0, tip[0]],
                    y=[0.0, tip[1]],
                    z=[0.0, tip[2]],
                )

                head = go.Cone(
                    x=[tip[0]], y=[tip[1]], z=[tip[2]],
                    u=[direction[0]],
                    v=[direction[1]],
                    w=[direction[2]],
                )

                if initial:
                    shaft.update(
                        mode="lines+text",
                        line=dict(color=color, width=2),
                        text=["", symbol + subscript],
                        textposition="top center",
                        textfont=dict(color=color, size=14),
                        showlegend=False,
                        hoverinfo="skip",
                    )

                    head.update(
                        anchor="tip",
                        sizemode="absolute",
                        sizeref=frame_head_size,
                        colorscale=[[0, color], [1, color]],
                        showscale=False,
                        showlegend=False,
                        hoverinfo="skip",
                    )

                traces.extend([shaft, head])

            return traces

        # --------------------------------------------------------
        # Initial figure
        # --------------------------------------------------------
        fig = make_subplots(
            rows=1, cols=2,
            specs=[[{"type": "scene"}, {"type": "scene"}]],
            subplot_titles=["Spatial frame e", "Body frame b"],
            horizontal_spacing=0.05,
        )

        k0 = frame_indices[0]
        initial_vectors = vector_traces(k0, initial=True)

        for j, dataset in enumerate(datasets):
            column = dataset[-1]

            for trace in initial_vectors[3*j:3*j + 3]:
                fig.add_trace(trace, row=1, col=column)

        vector_trace_indices = list(range(len(fig.data)))
        moving_frame_indices = []

        if show_coordinate_frames:
            # Fixed e-frame in the spatial panel.
            for trace in coordinate_traces(
                np.eye(3), "e", e_color, initial=True
            ):
                fig.add_trace(trace, row=1, col=1)

            # Fixed b-frame in the body panel.
            for trace in coordinate_traces(
                np.eye(3), "b", b_color, initial=True
            ):
                fig.add_trace(trace, row=1, col=2)

            # Rotating b-frame in the spatial panel.
            first_axis_trace = len(fig.data)

            for trace in coordinate_traces(
                R[k0], "b", b_color, initial=True
            ):
                fig.add_trace(trace, row=1, col=1)

            moving_frame_indices = list(
                range(first_axis_trace, len(fig.data))
            )

        # --------------------------------------------------------
        # Animation frames: update geometry only
        # --------------------------------------------------------
        animated_indices = vector_trace_indices + moving_frame_indices

        frames = []
        for k in frame_indices:
            updates = vector_traces(k)

            if show_coordinate_frames:
                updates.extend(
                    coordinate_traces(R[k], "b", b_color)
                )

            frames.append(
                go.Frame(
                    name=str(k),
                    data=updates,
                    traces=animated_indices,
                )
            )

        fig.frames = frames

        # --------------------------------------------------------
        # Layout and playback controls
        # --------------------------------------------------------
        def scene_layout(frame):
            return dict(
                xaxis=dict(
                    title=f"{frame}₁ component",
                    range=[-extent, extent],
                    autorange=False,
                ),
                yaxis=dict(
                    title=f"{frame}₂ component",
                    range=[-extent, extent],
                    autorange=False,
                ),
                zaxis=dict(
                    title=f"{frame}₃ component",
                    range=[-extent, extent],
                    autorange=False,
                ),
                aspectmode="cube",
                uirevision="keep-camera",
            )

        jump_options = dict(
            frame=dict(duration=0, redraw=True),
            transition=dict(duration=0),
            mode="immediate",
        )

        fig.update_layout(
            title=title,
            height=height,
            scene=scene_layout("e"),
            scene2=scene_layout("b"),
            margin=dict(l=10, r=10, t=80, b=160),

            legend=dict(
                orientation="h",
                x=0.5,
                xanchor="center",
                y=-0.04,
                yanchor="top",
                font=dict(size=12),
                groupclick="togglegroup",
                uirevision="keep-visibility",
            ),

            updatemenus=[dict(
                type="buttons",
                direction="left",
                x=0.5,
                xanchor="center",
                y=-0.25,
                yanchor="top",
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[None, dict(
                            frame=dict(
                                duration=frame_duration,
                                redraw=True,
                            ),
                            transition=dict(duration=0),
                            fromcurrent=True,
                            mode="immediate",
                        )],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[[None], dict(
                            frame=dict(duration=0, redraw=False),
                            transition=dict(duration=0),
                            mode="immediate",
                        )],
                    ),
                    dict(
                        label="Reset",
                        method="animate",
                        args=[[str(k0)], jump_options],
                    ),
                ],
            )],

            sliders=[dict(
                active=0,
                x=0.08,
                len=0.84,
                y=-0.13,
                currentvalue=dict(prefix="Time: ", suffix=" s"),
                steps=[
                    dict(
                        label=f"{time[k]:.2f}",
                        method="animate",
                        args=[[str(k)], jump_options],
                    )
                    for k in frame_indices
                ],
            )],
        )

        if show:
            fig.show()

        return fig, spatial

    def plot_momentum_energy_intersection(
        self,
        *,
        parameters: dict,
        ICOmega: np.ndarray,
        ICR: np.ndarray | None = None,
        grid_phi: int = 50,
        grid_theta: int = 100,
        tol: float = 1e-3,
        overlay_spatial: bool = False,
        sphere_opacity: float = 0.20,
        ellipsoid_opacity: float = 0.25,
        title: str | None = None,
        show: bool = True,
    ):
        """
        Plot the angular-momentum sphere, energy ellipsoid, and their intersection.

        The main plot uses BODY angular-momentum components Pi:
            ||Pi|| = h,
            Pi.T @ inv(II) @ Pi = 2*KE.

        The intersection is drawn as continuous dark curves, computed directly
        from these equations rather than detected using a surface-grid tolerance.

        Parameters
        ----------
        parameters : dict
            Must contain 'II': the symmetric positive-definite body-frame inertia
            tensor about the center of mass, or about a fixed pivot.
        ICOmega : (3,) array-like
            Initial BODY angular velocity Omega_0. This differs from the spatial
            angular velocity used in the simulator's state:
                ICOmega = ICR.T @ IComega.
        ICR : (3,3) array-like, optional
            Initial rotation mapping body components to spatial components.
        grid_phi, grid_theta : int
            Surface sampling resolutions. Curve resolution is chosen separately.
        tol : float
            Retained for compatibility with existing calls. No longer used:
            the intersection is computed directly.
        overlay_spatial : bool
            If True, requires ICR and adds a rotated copy of the energy ellipsoid
            and intersection using this fixed orientation. This is an instantaneous
            geometric overlay, NOT a spatial angular-momentum trajectory.
        sphere_opacity, ellipsoid_opacity : float
            Surface opacities between zero and one.
        title : str, optional
            Figure title.
        show : bool
            Whether to display the figure.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            The constructed figure.
        info : dict
            Initial momenta, energy, eigensystem, intersection curves and
            isolated points. surfaces_coincide flags coincident surfaces.
            Each curve has shape (3, N) in body components.

        Notes
        -----
        For torque-free motion, the body angular momentum follows the intersection,
        while spatial angular momentum remains constant. The plotted intersection
        includes all components compatible with the selected energy and magnitude.

        At limiting energy levels, the intersection can reduce to equilibrium
        points. For isotropic inertia, the sphere and ellipsoid coincide, so there
        is no unique intersection curve.
        """

        II = np.asarray(parameters["II"], dtype=float)
        if II.shape != (3, 3) or not np.all(np.isfinite(II)):
            raise ValueError("parameters['II'] must be a finite 3x3 matrix.")
        if not np.allclose(II, II.T, rtol=1e-10, atol=1e-12):
            raise ValueError("The inertia tensor must be symmetric.")

        lam, Q = np.linalg.eigh(II)
        if np.any(lam <= 0):
            raise ValueError("The inertia tensor must be positive definite.")

        ICOmega = np.asarray(ICOmega, dtype=float).reshape(3)
        if not np.all(np.isfinite(ICOmega)):
            raise ValueError("ICOmega must contain finite values.")

        if grid_phi < 8 or grid_theta < 16:
            raise ValueError("Use grid_phi >= 8 and grid_theta >= 16.")

        R = None
        if ICR is not None:
            R = np.asarray(ICR, dtype=float).reshape(3, 3)
            if (
                not np.allclose(R.T @ R, np.eye(3), atol=1e-8)
                or not np.isclose(np.linalg.det(R), 1.0, atol=1e-8)
            ):
                raise ValueError("ICR must be a rotation matrix.")

        if overlay_spatial and R is None:
            raise ValueError("ICR is required when overlay_spatial=True.")

        pi0_body = II @ ICOmega
        magPi = float(np.linalg.norm(pi0_body))
        KE = float(0.5 * ICOmega @ pi0_body)

        # Unit-sphere grid used for both surfaces.
        phi = np.linspace(0, np.pi, grid_phi)
        theta = np.linspace(0, 2 * np.pi, grid_theta)
        PHI, THETA = np.meshgrid(phi, theta, indexing="ij")

        unit_sphere = np.stack([
            np.sin(PHI) * np.cos(THETA),
            np.sin(PHI) * np.sin(THETA),
            np.cos(PHI),
        ])
        shape = unit_sphere.shape

        sphere = magPi * unit_sphere
        axes = np.sqrt(2 * KE * lam)
        ellipsoid = (
            Q @ (axes[:, None] * unit_sphere.reshape(3, -1))
        ).reshape(shape)

        # Compute the intersection in principal-axis components.
        #
        # On ||Pi|| = h, the energy equation becomes
        #     sum(c_i * Pi_i**2) = 0,
        # where c_i = 1/lam_i - 2*KE/h**2.
        curves = []
        points = []
        coincident = False

        s = np.linspace(0, 2 * np.pi, max(1200, 12 * grid_theta))
        eye = np.eye(3)

        if magPi == 0:
            points.append(np.zeros(3))
        else:
            inverse_moments = 1.0 / lam
            c = inverse_moments - 2 * KE / magPi**2
            eps = 1e-12 * np.max(inverse_moments)

            zero = np.flatnonzero(np.abs(c) <= eps)
            positive = np.flatnonzero(c > eps)
            negative = np.flatnonzero(c < -eps)

            if len(zero) == 3:
                coincident = True

            elif len(zero) == 2:
                # A great circle in the two-dimensional zero eigenspace.
                j, k = zero
                principal = magPi * (
                    eye[:, j, None] * np.cos(s)
                    + eye[:, k, None] * np.sin(s)
                )
                curves.append(Q @ principal)

            elif len(zero) == 1:
                z = zero[0]

                if len(positive) == 1 and len(negative) == 1:
                    # Critical energy: two great circles containing
                    # the intermediate-axis equilibria.
                    j, k = positive[0], negative[0]
                    for sign in (-1, 1):
                        direction = (
                            np.sqrt(-c[k]) * eye[:, j]
                            + sign * np.sqrt(c[j]) * eye[:, k]
                        )
                        direction /= np.linalg.norm(direction)
                        principal = magPi * (
                            eye[:, z, None] * np.cos(s)
                            + direction[:, None] * np.sin(s)
                        )
                        curves.append(Q @ principal)
                else:
                    # Extremal energy: two equilibrium points.
                    points.extend([
                        magPi * Q[:, z],
                        -magPi * Q[:, z],
                    ])

            else:
                # One coefficient has the opposite sign from the other two.
                if len(positive) == 1:
                    single, pair = positive[0], negative
                else:
                    single, pair = negative[0], positive

                j, k = pair
                root = np.sqrt(np.maximum(
                    -(c[j] * np.cos(s)**2 + c[k] * np.sin(s)**2)
                    / c[single],
                    0.0,
                ))

                for sign in (-1, 1):
                    principal = np.zeros((3, len(s)))
                    principal[j] = np.cos(s)
                    principal[k] = np.sin(s)
                    principal[single] = sign * root
                    principal *= magPi / np.linalg.norm(principal, axis=0)
                    curves.append(Q @ principal)

        fig = go.Figure()

        def add_surface(surface, color, opacity, name):
            fig.add_trace(go.Surface(
                x=surface[0],
                y=surface[1],
                z=surface[2],
                surfacecolor=np.zeros_like(surface[0]),
                colorscale=[[0, color], [1, color]],
                cmin=0,
                cmax=1,
                showscale=False,
                showlegend=True,
                opacity=opacity,
                name=name,
                hoverinfo="skip",
                lighting=dict(ambient=0.8, diffuse=0.5, specular=0.1),
            ))

        add_surface(
            sphere, "#AECDE8", sphere_opacity,
            "Angular-momentum sphere",
        )
        add_surface(
            ellipsoid, "#F2C4AE", ellipsoid_opacity,
            "Energy ellipsoid",
        )

        def add_curves(curve_list, color, name, dash="solid"):
            # None separates disconnected curves.
            coordinates = [[], [], []]
            for curve in curve_list:
                for axis in range(3):
                    coordinates[axis].extend(curve[axis].tolist())
                    coordinates[axis].append(None)

            if curve_list:
                fig.add_trace(go.Scatter3d(
                    x=coordinates[0],
                    y=coordinates[1],
                    z=coordinates[2],
                    mode="lines",
                    line=dict(color=color, width=8, dash=dash),
                    name=name,
                    connectgaps=False,
                    hoverinfo="skip",
                ))

        add_curves(curves, "#29243D", "Intersection")

        # Isolated equilibria cannot be represented by a curve.
        if points:
            pts = np.column_stack(points)
            fig.add_trace(go.Scatter3d(
                x=pts[0], y=pts[1], z=pts[2],
                mode="markers",
                marker=dict(size=6, color="#29243D"),
                name="Degenerate intersection",
            ))

        if overlay_spatial:
            rotated_ellipsoid = (
                R @ ellipsoid.reshape(3, -1)
            ).reshape(shape)

            # The rotated sphere is identical, so do not draw it twice.
            add_surface(
                rotated_ellipsoid, "#D0BCE3", 0.15,
                "Energy ellipsoid at R(0), spatial components",
            )
            add_curves(
                [R @ curve for curve in curves],
                "#9C4767",
                "Intersection rotated by R(0)",
                dash="dash",
            )

            if points:
                pts = R @ np.column_stack(points)
                fig.add_trace(go.Scatter3d(
                    x=pts[0], y=pts[1], z=pts[2],
                    mode="markers",
                    marker=dict(size=6, color="#9C4767"),
                    name="Rotated degenerate intersection",
                ))

        if coincident:
            fig.add_annotation(
                text="The two surfaces coincide; there is no unique intersection curve.",
                x=0.5, y=1.02,
                xref="paper", yref="paper",
                showarrow=False,
            )

        extent = 1.1 * max(magPi, float(np.max(axes)))
        if extent == 0:
            extent = 1.0
        axis_range = [-extent, extent]

        fig.update_layout(
            title=title or (
                "Angular-momentum sphere and energy ellipsoid "
                "(body components Π)"
            ),
            scene=dict(
                xaxis=dict(title="Π₁", range=axis_range, autorange=False),
                yaxis=dict(title="Π₂", range=axis_range, autorange=False),
                zaxis=dict(title="Π₃", range=axis_range, autorange=False),
                aspectmode="cube",
            ),
            legend=dict(orientation="h", y=-0.10),
            margin=dict(l=10, r=10, b=80, t=70),
            showlegend=True,
        )

        if show:
            fig.show()

        info = {
            "magPi": magPi,
            "KE": KE,
            "pi0_body": pi0_body,
            "pi0_spatial": R @ pi0_body if R is not None else None,
            "eigvals": lam,
            "eigvecs": Q,
            "intersection_curves": curves,
            "intersection_points": points,
            "surfaces_coincide": coincident,
        }
        return fig, info

    def plot_momentum_sphere(
        self,
        inertia=(3.0, 2.0, 1.0),
        h=1.0,
        curves_per_family=4,
        samples=500,
        show_arrows=True,
        sphere_opacity=0.85,
        perspective=True,
        sphere_inset=0.005,
        width=850,
        height=850,
        show=True,
    ):
        """
        Plot free rigid-body angular momentum curves on a fixed sphere.

        Parameters
        ----------
        inertia : length-3 sequence
            Principal moments, ordered I1 > I2 > I3 > 0.
        h : float
            Positive angular momentum magnitude. The sphere is fixed while
            energy varies between the two principal-axis extrema.
        curves_per_family : int
            Number of regular energy levels on each side of Ecrit.
            Each energy level produces two closed curves.
        samples : int
            Number of samples per closed curve.
        show_arrows : bool
            Show the direction of motion, Pi_dot = Pi x I^{-1} Pi.
        sphere_opacity : float, default 0.85
            Sphere opacity between 0 and 1:
            0 = transparent; 1 = opaque, hiding rear curves.
            Intermediate values allow rear curves to remain visible.
        perspective : bool
            True for perspective projection; False for orthographic.
        sphere_inset : float, default 0.005
            Fractional reduction of the rendered sphere radius to reduce
            overlap artifacts. Curves remain on the exact sphere |Pi| = h.
            This is a visual adjustment only.
        width, height : int
            Figure dimensions in pixels.
        show : bool
            Display the figure.

        Returns
        -------
        fig : plotly.graph_objects.Figure
            Interactive figure with an opacity slider.

        Notes
        -----
        The curves are exact parametrizations of the conserved-surface
        intersections, sampled for plotting. Their parameter is not time;
        arrows are calculated from Euler's equations.

        Plotly's transparent 3D rendering may produce minor depth-sorting
        artifacts. Rear curves are not explicitly dashed.
        """
        I = np.asarray(inertia, dtype=float)

        if I.shape != (3,) or not np.all(np.isfinite(I)):
            raise ValueError("inertia must contain three finite moments.")
        if not (I[0] > I[1] > I[2] > 0):
            raise ValueError("Require I1 > I2 > I3 > 0.")
        if not np.isfinite(h) or h <= 0:
            raise ValueError("h must be positive.")
        if not isinstance(curves_per_family, (int, np.integer)):
            raise ValueError("curves_per_family must be an integer.")
        if not isinstance(samples, (int, np.integer)):
            raise ValueError("samples must be an integer.")
        if curves_per_family < 1 or samples < 32:
            raise ValueError("Use curves_per_family >= 1 and samples >= 32.")
        if not 0 <= sphere_opacity <= 1:
            raise ValueError("sphere_opacity must lie between 0 and 1.")
        if not 0 <= sphere_inset < 0.05:
            raise ValueError("Use 0 <= sphere_inset < 0.05.")

        invI = 1.0 / I
        Emin = h**2 / (2.0 * I[0])
        Ecrit = h**2 / (2.0 * I[1])
        Emax = h**2 / (2.0 * I[2])

        fig = go.Figure()

        # Slightly inset the rendered sphere to avoid overlap artifacts.
        polar = np.linspace(0.0, np.pi, 100)
        azimuth = np.linspace(0.0, 2.0 * np.pi, 200)
        p, a = np.meshgrid(polar, azimuth, indexing="ij")
        radius = (1.0 - sphere_inset) * h

        # Keep this as trace 0: the opacity slider targets it.
        fig.add_trace(go.Surface(
            x=radius * np.sin(p) * np.cos(a),
            y=radius * np.sin(p) * np.sin(a),
            z=radius * np.cos(p),
            surfacecolor=np.zeros_like(p),
            colorscale=[[0, "#DCE3EA"], [1, "#DCE3EA"]],
            showscale=False,
            opacity=sphere_opacity,
            hoverinfo="skip",
            showlegend=False,
            name="Angular momentum sphere",
            lighting=dict(
                ambient=0.65,
                diffuse=0.75,
                specular=0.08,
                roughness=0.9,
            ),
            lightposition=dict(x=100, y=150, z=200),
        ))

        def add_direction_arrow(P, color, group, index):
            """Draw an arrow tangent to the Euler vector field."""
            point = P[index]
            velocity = np.cross(point, invI * point)
            speed = np.linalg.norm(velocity)

            if speed <= 1e-12 * h**2 * np.max(invI):
                return

            tangent = velocity / speed

            fig.add_trace(go.Cone(
                x=[point[0]],
                y=[point[1]],
                z=[point[2]],
                u=[tangent[0]],
                v=[tangent[1]],
                w=[tangent[2]],
                anchor="center",
                sizemode="absolute",
                sizeref=0.07 * h,
                colorscale=[[0, color], [1, color]],
                showscale=False,
                showlegend=False,
                legendgroup=group,
                hoverinfo="skip",
            ))

        def add_curve(
            P, color, name, group, energy,
            legend=False, line_width=3, arrows=2,
        ):
            fig.add_trace(go.Scatter3d(
                x=P[:, 0],
                y=P[:, 1],
                z=P[:, 2],
                mode="lines",
                line=dict(color=color, width=line_width),
                name=name,
                legendgroup=group,
                showlegend=legend,
                hovertemplate=(
                    f"E = {energy:.5g}<br>"
                    "Π₁ = %{x:.4g}<br>"
                    "Π₂ = %{y:.4g}<br>"
                    "Π₃ = %{z:.4g}<extra></extra>"
                ),
            ))

            if show_arrows:
                for fraction in np.linspace(0.25, 0.75, arrows):
                    index = int(fraction * (len(P) - 1))
                    add_direction_arrow(P, color, group, index)

        def regular_curves(E):
            """Return both regular intersection components."""
            c = invI - 2.0 * E / h**2

            # Below Ecrit, Pi1 retains its sign; above Ecrit, Pi3 does.
            isolated = 0 if E < Ecrit else 2
            j, k = [index for index in range(3) if index != isolated]

            t = np.linspace(0.0, 2.0 * np.pi, samples)
            P = np.zeros((samples, 3))
            P[:, j] = np.cos(t)
            P[:, k] = np.sin(t)

            squared = -(
                c[j] * np.cos(t)**2 + c[k] * np.sin(t)**2
            ) / c[isolated]

            P[:, isolated] = np.sqrt(np.maximum(squared, 0.0))

            # Normalization preserves sum_i c_i Pi_i^2 = 0.
            P *= h / np.linalg.norm(P, axis=1, keepdims=True)

            other = P.copy()
            other[:, isolated] *= -1.0
            return P, other

        # Regular energy levels, excluding extrema and the separatrix.
        fractions = np.linspace(0.08, 0.88, curves_per_family)

        families = [
            (
                Emin + fractions * (Ecrit - Emin),
                "#154C79",  # Dark blue: below critical energy
                "Emin < E < Ecrit",
                "low",
            ),
            (
                Emax - fractions * (Emax - Ecrit),
                "#176B45",  # Dark green: above critical energy
                "Ecrit < E < Emax",
                "high",
            ),
        ]

        for energies, color, name, group in families:
            first = True
            for E in energies:
                for P in regular_curves(E):
                    add_curve(
                        P, color, name, group, E,
                        legend=first,
                    )
                    first = False

        # Separatrix: -A Pi1^2 + B Pi3^2 = 0.
        A = invI[1] - invI[0]
        B = invI[2] - invI[1]
        slope = np.sqrt(A / B)
        e2 = np.array([0.0, 1.0, 0.0])

        # Split the two great circles into four connecting branches.
        first = True
        for sign in (-1.0, 1.0):
            direction = np.array([1.0, 0.0, sign * slope])
            direction /= np.linalg.norm(direction)

            for start in (0.0, np.pi):
                t = np.linspace(start, start + np.pi, samples // 2)
                P = h * (
                    np.cos(t)[:, None] * e2
                    + np.sin(t)[:, None] * direction
                )

                add_curve(
                    P,
                    color="#D1495B",
                    name="Separatrix: E = Ecrit",
                    group="critical",
                    energy=Ecrit,
                    legend=first,
                    line_width=5,
                    arrows=1,
                )
                first = False

        # Principal-axis relative equilibria.
        stable = h * np.array([
            [1, 0, 0], [-1, 0, 0],
            [0, 0, 1], [0, 0, -1],
        ])
        unstable = h * np.array([
            [0, 1, 0], [0, -1, 0],
        ])

        for points, color, name in [
            (stable, "#202020", "Stable equilibria"),
            (unstable, "#D1495B", "Unstable equilibria"),
        ]:
            fig.add_trace(go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode="markers",
                marker=dict(size=5, color=color),
                name=name,
                hovertemplate=(
                    "Π = (%{x:.3g}, %{y:.3g}, %{z:.3g})"
                    "<extra>%{fullData.name}</extra>"
                ),
            ))

        # Coordinate axes through the sphere.
        extent = 1.35 * h

        for index, label in enumerate(["Π₁", "Π₂", "Π₃"]):
            direction = np.eye(3)[index]
            endpoints = np.array([
                -extent * direction,
                extent * direction,
            ])

            fig.add_trace(go.Scatter3d(
                x=endpoints[:, 0],
                y=endpoints[:, 1],
                z=endpoints[:, 2],
                mode="lines",
                line=dict(color="#666666", width=2),
                hoverinfo="skip",
                showlegend=False,
            ))

            tip = extent * direction
            fig.add_trace(go.Cone(
                x=[tip[0]], y=[tip[1]], z=[tip[2]],
                u=[direction[0]],
                v=[direction[1]],
                w=[direction[2]],
                anchor="tip",
                sizemode="absolute",
                sizeref=0.07 * h,
                colorscale=[[0, "#333333"], [1, "#333333"]],
                showscale=False,
                showlegend=False,
                hoverinfo="skip",
            ))

            label_point = 1.10 * tip
            fig.add_trace(go.Scatter3d(
                x=[label_point[0]],
                y=[label_point[1]],
                z=[label_point[2]],
                mode="text",
                text=[label],
                textfont=dict(size=22, color="black"),
                showlegend=False,
                hoverinfo="skip",
            ))

        # Interactive opacity control, including the supplied initial value.
        opacity_values = np.unique(np.round(
            np.append(np.linspace(0.0, 1.0, 21), sphere_opacity),
            6,
        ))
        active = int(np.argmin(np.abs(opacity_values - sphere_opacity)))

        slider_steps = [
            dict(
                method="restyle",
                args=[{"opacity": float(value)}, [0]],
                label=f"{value:.2f}",
            )
            for value in opacity_values
        ]

        axis = dict(
            visible=False,
            range=[-1.55 * h, 1.55 * h],
            autorange=False,
        )

        fig.update_layout(
            title="Free rigid body: angular momentum curves",
            width=width,
            height=height,
            paper_bgcolor="white",
            margin=dict(l=10, r=10, t=65, b=170),
            scene=dict(
                xaxis=axis,
                yaxis=axis,
                zaxis=axis,
                aspectmode="cube",
                bgcolor="white",
                uirevision="momentum-sphere-camera",
                camera=dict(
                    eye=dict(x=1.55, y=1.65, z=1.10),
                    up=dict(x=0, y=0, z=1),
                    projection=dict(
                        type="perspective" if perspective else "orthographic"
                    ),
                ),
            ),
            legend=dict(
                orientation="h",
                x=0.5,
                xanchor="center",
                y=-0.03,
                yanchor="top",
                itemsizing="constant",
                groupclick="togglegroup",
            ),
            sliders=[dict(
                active=active,
                steps=slider_steps,
                x=0.15,
                len=0.70,
                y=-0.16,
                currentvalue=dict(prefix="Sphere opacity: "),
                pad=dict(t=15),
            )],
        )

        if show:
            fig.show()

        return fig

    def plot_energy_ellipsoid(
        self,
        inertia=(3.0, 2.0, 1.0),
        E=0.5,
        curves_per_family=1,
        samples=600,
        ellipsoid_opacity=0.65,
        surface_inset=0.004,
        show_wireframe=True,
        perspective=True,
        show=True,
        show_spheres=True,
        sphere_opacity=0.12,
    ):
        """Plot fixed-energy intersections with angular momentum spheres.

        Supply principal moments inertia = (I1, I2, I3) with I1 > I2 > I3 > 0
        and rotational energy E > 0. The blue and green curves have momentum
        radii above and below sqrt(2*E*I2), respectively. Red curves mark
        the critical intersection through the intermediate-axis equilibria.

        curves_per_family selects the number of radii on each side of the
        critical value. samples sets the curve resolution (at least 32).
        show_spheres adds one representative sphere from each family;
        sphere_opacity controls both. The slider adjusts ellipsoid_opacity.
        surface_inset affects the rendered surface, not the intersections.
        show_wireframe toggles surface lines and perspective selects the
        camera projection. Return the Plotly figure and display it if show.
        """
        I = np.asarray(inertia, dtype=float)

        if I.shape != (3,) or not np.all(np.isfinite(I)):
            raise ValueError("inertia must contain three finite moments.")
        if not (I[0] > I[1] > I[2] > 0):
            raise ValueError("Require I1 > I2 > I3 > 0.")
        if not np.isfinite(E) or E <= 0:
            raise ValueError("E must be positive.")
        if not 0 <= ellipsoid_opacity <= 1:
            raise ValueError("ellipsoid_opacity must lie between 0 and 1.")
        if not 0 <= surface_inset < 0.05:
            raise ValueError("Use 0 <= surface_inset < 0.05.")
        if (
            not isinstance(curves_per_family, (int, np.integer))
            or curves_per_family < 1
        ):
            raise ValueError("curves_per_family must be a positive integer.")
        if not isinstance(samples, (int, np.integer)) or samples < 32:
            raise ValueError("samples must be an integer >= 32.")

        invI = 1.0 / I
        axes = np.sqrt(2.0 * E * I)

        hmin, hcrit, hmax = axes[2], axes[1], axes[0]

        blue = "#154C79"
        green = "#176B45"
        red = "#D1495B"

        fig = go.Figure()

        # Fixed energy ellipsoid: Pi^T I^{-1} Pi = 2E.
        polar = np.linspace(0.0, np.pi, 100)
        azimuth = np.linspace(0.0, 2.0 * np.pi, 180)
        p, a = np.meshgrid(polar, azimuth, indexing="ij")

        inset_axes = (1.0 - surface_inset) * axes

        # Trace 0 is controlled by the opacity slider.
        fig.add_trace(go.Surface(
            x=inset_axes[0] * np.sin(p) * np.cos(a),
            y=inset_axes[1] * np.sin(p) * np.sin(a),
            z=inset_axes[2] * np.cos(p),
            surfacecolor=np.zeros_like(p),
            colorscale=[[0, "#DFE5EB"], [1, "#DFE5EB"]],
            opacity=ellipsoid_opacity,
            showscale=False,
            showlegend=False,
            hoverinfo="skip",
            lighting=dict(
                ambient=0.7,
                diffuse=0.6,
                specular=0.08,
                roughness=0.9,
            ),
        ))

        def add_line(P, color, width=3, name=None, group=None,
                     legend=False, h=None):
            fig.add_trace(go.Scatter3d(
                x=P[:, 0],
                y=P[:, 1],
                z=P[:, 2],
                mode="lines",
                line=dict(color=color, width=width),
                name=name,
                legendgroup=group,
                showlegend=legend,
                hoverinfo="skip" if h is None else None,
                hovertemplate=None if h is None else (
                    f"E = {E:.5g}<br>h = {h:.5g}<br>"
                    "Π₁ = %{x:.4g}<br>"
                    "Π₂ = %{y:.4g}<br>"
                    "Π₃ = %{z:.4g}<extra></extra>"
                ),
            ))

        # Light wireframe, slightly outside the inset surface but inside
        # the exact ellipsoid so that colored curves stand out.
        if show_wireframe:
            wire_axes = (1.0 - 0.5 * surface_inset) * axes
            t = np.linspace(0.0, 2.0 * np.pi, 250)

            for latitude in np.linspace(0.0, np.pi, 9)[1:-1]:
                P = np.column_stack([
                    wire_axes[0] * np.sin(latitude) * np.cos(t),
                    wire_axes[1] * np.sin(latitude) * np.sin(t),
                    np.full_like(t, wire_axes[2] * np.cos(latitude)),
                ])
                add_line(P, "#A3ABB3", width=1)

            t = np.linspace(0.0, np.pi, 200)
            for longitude in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
                P = np.column_stack([
                    wire_axes[0] * np.sin(t) * np.cos(longitude),
                    wire_axes[1] * np.sin(t) * np.sin(longitude),
                    wire_axes[2] * np.cos(t),
                ])
                add_line(P, "#A3ABB3", width=1)

        def intersection_curves(h):
            """Exact intersection components for a noncritical radius."""
            c = invI - 2.0 * E / h**2
            isolated = 0 if h > hcrit else 2
            j, k = [index for index in range(3) if index != isolated]

            t = np.linspace(0.0, 2.0 * np.pi, samples)
            P = np.zeros((samples, 3))
            P[:, j] = np.cos(t)
            P[:, k] = np.sin(t)

            squared = -(
                c[j] * np.cos(t)**2 + c[k] * np.sin(t)**2
            ) / c[isolated]

            P[:, isolated] = np.sqrt(np.maximum(squared, 0.0))
            P *= h / np.linalg.norm(P, axis=1, keepdims=True)

            other = P.copy()
            other[:, isolated] *= -1
            return P, other

        # Choose radii by spacing h^2 within each admissible interval.
        fractions = (
            np.array([0.45])
            if curves_per_family == 1
            else np.linspace(0.15, 0.85, curves_per_family)
        )

        families = [
            (
                np.sqrt(hcrit**2 + fractions * (hmax**2 - hcrit**2)),
                blue,
                "h > hcrit",
                "above",
            ),
            (
                np.sqrt(hcrit**2 - fractions * (hcrit**2 - hmin**2)),
                green,
                "h < hcrit",
                "below",
            ),
        ]

        if not 0 <= sphere_opacity <= 1:
            raise ValueError("sphere_opacity must lie between 0 and 1.")

        if show_spheres:
            # Display one representative sphere from each family.
            # With curves_per_family=1, these match the two plotted radii exactly.
            for radii, color, name, group in families:
                radius = radii[len(radii) // 2]

                fig.add_trace(go.Surface(
                    x=radius * np.sin(p) * np.cos(a),
                    y=radius * np.sin(p) * np.sin(a),
                    z=radius * np.cos(p),
                    surfacecolor=np.zeros_like(p),
                    colorscale=[[0, color], [1, color]],
                    opacity=sphere_opacity,
                    showscale=False,
                    showlegend=False,
                    legendgroup=group,
                    name=f"Sphere: {name}",
                    hoverinfo="skip",
                    lighting=dict(
                        ambient=0.85,
                        diffuse=0.35,
                        specular=0.05,
                        roughness=0.9,
                    ),
                ))


        for radii, color, name, group in families:
            first = True
            for h in radii:
                for P in intersection_curves(h):
                    add_line(
                        P, color, width=5, name=name,
                        group=group, legend=first, h=h,
                    )
                    first = False

        # Critical intersection: two great circles on the hcrit sphere.
        slope = np.sqrt(
            (invI[1] - invI[0]) / (invI[2] - invI[1])
        )
        e2 = np.array([0.0, 1.0, 0.0])
        t = np.linspace(0.0, 2.0 * np.pi, samples)

        for index, sign in enumerate((-1.0, 1.0)):
            direction = np.array([1.0, 0.0, sign * slope])
            direction /= np.linalg.norm(direction)

            P = hcrit * (
                np.cos(t)[:, None] * e2
                + np.sin(t)[:, None] * direction
            )
            add_line(
                P, red, width=6,
                name="h = hcrit: separatrix",
                group="critical",
                legend=(index == 0),
                h=hcrit,
            )

        # Intermediate-axis equilibria shared by the critical curves.
        fig.add_trace(go.Scatter3d(
            x=[0.0, 0.0],
            y=[hcrit, -hcrit],
            z=[0.0, 0.0],
            mode="markers",
            marker=dict(size=5, color=red),
            name="Intermediate-axis equilibria",
            legendgroup="critical",
            showlegend=False,
            hovertemplate=(
                "Intermediate-axis equilibrium<br>"
                "Π = (%{x:.4g}, %{y:.4g}, %{z:.4g})"
                "<extra></extra>"
            ),
        ))

        # Axis labels outside the ellipsoid.
        for index, label in enumerate(["Π₁", "Π₂", "Π₃"]):
            point = np.zeros(3)
            point[index] = 1.15 * axes[index]

            fig.add_trace(go.Scatter3d(
                x=[point[0]], y=[point[1]], z=[point[2]],
                mode="text",
                text=[label],
                textfont=dict(size=21, color="#303030"),
                showlegend=False,
                hoverinfo="skip",
            ))

        opacity_values = np.unique(np.round(
            np.append(np.linspace(0.0, 1.0, 21), ellipsoid_opacity),
            6,
        ))

        fig.update_layout(
            title="Fixed energy ellipsoid: angular momentum intersections",
            width=900,
            height=750,
            paper_bgcolor="white",
            margin=dict(l=10, r=10, t=65, b=150),
            scene=dict(
                xaxis=dict(visible=False, range=[-1.25 * hmax, 1.25 * hmax]),
                yaxis=dict(visible=False, range=[-1.25 * hmax, 1.25 * hmax]),
                zaxis=dict(visible=False, range=[-1.25 * hmax, 1.25 * hmax]),
                aspectmode="data",
                bgcolor="white",
                uirevision="energy-ellipsoid-camera",
                camera=dict(
                    eye=dict(x=0.35, y=2.0, z=0.65),
                    up=dict(x=0, y=0, z=1),
                    projection=dict(
                        type="perspective" if perspective else "orthographic"
                    ),
                ),
            ),
            legend=dict(
                orientation="h",
                x=0.5,
                xanchor="center",
                y=-0.03,
                yanchor="top",
                itemsizing="constant",
                groupclick="togglegroup",
            ),
            sliders=[dict(
                active=int(np.argmin(
                    np.abs(opacity_values - ellipsoid_opacity)
                )),
                x=0.15,
                len=0.70,
                y=-0.14,
                currentvalue=dict(prefix="Ellipsoid opacity: "),
                steps=[
                    dict(
                        method="restyle",
                        args=[{"opacity": float(value)}, [0]],
                        label=f"{value:.2f}",
                    )
                    for value in opacity_values
                ],
            )],
        )

        if show:
            fig.show()

        return fig

    # ------------------------------------------------------------------------
    # 4. General dynamical systems: models and simulation
    # ------------------------------------------------------------------------

    def LinearSystemModel(self, X, t, A):
        """Return the derivative A @ X for a linear autonomous system.

        X is a one-dimensional state and A is the system matrix. The unused
        time t keeps the signature compatible with odeint. Pass this bound
        method to simulate_dy_system with sys_para=A.
        """
        # Compute the time derivative of the state vector using the system matrix
        dXdt = A @ X
        return dXdt

    def simulate_dy_system(self, dynamic_system_model, t_max, dt, x0, sys_para, fig_title, x_label, y_label):
        """Integrate a first-order system with SciPy and plot each component.

        dynamic_system_model(X, t, sys_para) must return a derivative with
        the same length as x0. sys_para is passed as one object. Output
        times are evenly spaced from 0 to t_max with int(t_max/dt + 1)
        samples; dt is a requested output interval, not the solver step.
        Use positive dt and t_max >= dt.

        fig_title, x_label and y_label set the Plotly title and axis labels.
        The method displays the figure and returns (t, sol, fig), where
        sol[k, j] is component j at time t[k].
        """
        # Generate time points for the simulation
        t = np.linspace(0, t_max, int(t_max / dt + 1))

        # Solve the system of differential equations
        sol = odeint(dynamic_system_model, x0, t, args=(sys_para,))

        # Create a Plotly figure for visualization
        fig = go.Figure()

        # Add a line plot for each state variable
        for sol_col in sol.T:
            fig.add_trace(go.Scatter(x=t, y=sol_col, mode='lines+markers'))

        # Update the figure layout with titles and axis labels
        fig.update_layout(
            title=fig_title,
            xaxis=dict(title=x_label),
            yaxis=dict(title=y_label)
        )

        # Display the figure
        fig.show()

        # Return the time points, solution matrix, and figure
        return t, sol, fig

    # ------------------------------------------------------------------------
    # 5. General dynamical systems: animations
    # ------------------------------------------------------------------------

    def animate_particle_motion(self, xx, axis_range, fig_title):
        """Display a moving point on its complete three-dimensional path.

        xx contains one (x, y, z) position per sample. Supply axis_range as
        three [min, max] pairs and fig_title as the plot title. The blue
        path is visible from the first frame; the red marker moves along it.
        The method displays and returns the Plotly figure.
        """
        # Unpack the particle's trajectory into separate x, y, z coordinates
        x_vals, y_vals, z_vals = zip(*xx)

        # Define the initial position of the particle as a red marker
        trace_particle = go.Scatter3d(
            x=[x_vals[0]], y=[y_vals[0]], z=[z_vals[0]],  # Start with the first position
            mode="markers",  # Show as a marker
            marker=dict(color="red", size=10)  # Red marker with size 10
        )

        # Define the complete trajectory as a blue line
        trace_path = go.Scatter3d(
            x=x_vals, y=y_vals, z=z_vals,  # All trajectory points
            mode="lines",  # Show as a line
            line=dict(color="blue", width=2),  # Blue line with width 2
            name='Path'
        )

        # Define the layout of the plot
        layout = go.Layout(
            title_text=fig_title,  # Title of the figure
            hovermode="closest",  # Tooltip shows closest data point
            updatemenus=[dict(
                type="buttons",
                buttons=[dict(
                    label="Play",  # Play button for the animation
                    method="animate",
                    args=[None]
                )]
            )],
            scene=dict(  # 3D scene settings
                xaxis=dict(range=axis_range[0], autorange=False),  # Fixed x-axis range
                yaxis=dict(range=axis_range[1], autorange=False),  # Fixed y-axis range
                zaxis=dict(range=axis_range[2], autorange=False),  # Fixed z-axis range
                aspectratio=dict(x=1, y=1, z=1)  # Uniform aspect ratio
            )
        )

        # Create animation frames for each point in the trajectory
        frames = [go.Frame(
            data=[go.Scatter3d(
                x=[point[0]], y=[point[1]], z=[point[2]],  # Current position of the particle
                mode="markers",  # Show as a marker
                marker=dict(color="red", size=10),  # Red marker with size 10
                name='Particle'
            )]) for point in xx]

        # Create the Plotly figure with initial data, layout, and frames
        fig = go.Figure(data=[trace_particle, trace_path], layout=layout, frames=frames)

        # Display the figure
        fig.show()

        # Return the figure object
        return fig

    def animate_2D_scatter_plot(self, x, YY, xlabel, ylabel, title):
        """Animate successive profiles on a common horizontal grid.

        x has N samples. YY is a nonempty array of shape (frames, N);
        row k supplies the y values for frame k. xlabel, ylabel and title
        label the figure. The method returns a Plotly figure without
        displaying it; call fig.show() to start the interactive view.
        """
        # Define the layout of the plot
        layout = go.Layout(
            xaxis={'title': xlabel},  # Label for the x-axis
            yaxis={'title': ylabel, 'range': [1.1 * YY.min(), 1.1 * YY.max()]},  # Label and range for the y-axis
            title={'text': title, 'y': 0.9, 'x': 0.5, 'xanchor': 'center', 'yanchor': 'top'},  # Title styling
            scene=dict(aspectratio=dict(x=1, y=1)),  # Maintain aspect ratio
            hovermode="closest",  # Display closest data point information
            updatemenus=[dict(
                type="buttons",
                buttons=[
                    dict(
                        label="Play",  # Animation play button
                        method="animate",
                        args=[None]
                    )
                ]
            )]
        )

        # Create frames for each time step in YY
        frames = [go.Frame(data=[go.Scatter(x=x, y=y)]) for y in YY]

        # Initialize the figure with the first frame's data and the layout
        fig = go.Figure(data=[go.Scatter(x=x, y=YY[0, :])], layout=layout, frames=frames)

        # Return the figure object (can be displayed using fig.show())
        return fig

    # ------------------------------------------------------------------------
    # 6. Legacy methods retained for reference
    # ------------------------------------------------------------------------

    def eulers_method(self, dt, Tmax, parameters, ICs):
        """Legacy Euler integrator retained for reference only.

        This older interface uses [[R, o], omega, doto, Xc], with a velocity
        in the third slot instead of the spatial momentum used by RKMK.
        It references unregistered global callbacks and reads X before
        its first assignment. Use runga_kutta_method for simulations.
        """
        M, II = parameters.get('M',1.0), parameters.get('II',np.eye(3))
        invII = np.linalg.inv(II)
        timeSteps = np.arange(0, Tmax+dt, dt)
        R, o, omega, doto, Xc = ICs[0][0], ICs[0][1], ICs[1], ICs[2], ICs[3]
        spi = R @ II @ R.T @ omega
        p = M * doto
        Xout = [ICs]
        self.state=ICs
        for t in timeSteps:
            taue, fe = externalForceModel(self, parameters, X)
            taua, fa = actuator(self, parameters, t, X, taue, fe)

            dspi = taue + taua
            dp = fe + fa

            if np.linalg.norm(omega) >= 0.0001:
                nomega = omega / np.linalg.norm(omega)
                thetaomegat = dt * np.linalg.norm(omega)
                qomegat = np.concatenate(([np.cos(thetaomegat/2)], np.sin(thetaomegat/2) * nomega))
                R = self.r_from_quaternions(qomegat) @ R

            o += dt * doto
            spi += dt * dspi
            p += dt * dp
            doto = p / M
            omega = R @ invII @ R.T @ spi
            X = [[R, o], omega, doto, Xc]
            Xout.append(X)
            self.state=X
        self.trajectory=Xout
        return Xout

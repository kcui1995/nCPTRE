import numpy as np

def RK4_step(rho, Liouvillian_func, t, dt):
    # rho: density matrix in Liouville space
    # Liouvillian_func: function for the Liouville superoperator, it takes two parameters, t and rho
    # t: current time
    # dt: time step
    k1 = Liouvillian_func(t, rho)
    k2 = Liouvillian_func(t + dt/2, rho + dt*k1/2)
    k3 = Liouvillian_func(t + dt/2, rho + dt*k2/2)
    k4 = Liouvillian_func(t + dt, rho + dt*k3)

    return rho + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)


def RK4_propagator(init_rho, Liouvillian, dt, nsteps=10000):
    dimension = init_rho.shape[0]
    traj = np.zeros([nsteps,dimension],dtype=complex)

    rho_old = init_rho
    for step in range(nsteps):
        rho_new = RK4_step(rho_old, Liouvillian, step*dt, dt)
        rho_old = rho_new
        traj[step] = rho_new

    return traj

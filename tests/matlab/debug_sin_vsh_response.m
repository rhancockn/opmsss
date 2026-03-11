function out = debug_sin_vsh_response(r_sphere, R, EX, EY, EZ, l, m)
mu0 = 1.25664e-6;
mag_size = 21e-3;
d = sqrt(3/5) * mag_size / 2;
D = [0 0; d d; -d d; -d -d; d -d; 0 d; 0 -d; d 0; -d 0]';
weights = [16/81 25/324 25/324 25/324 25/324 10/81 10/81 10/81 10/81]';

r = R - r_sphere;
for j = 1:length(weights)
    r_this = r + D(1, j) * EX + D(2, j) * EY;
    rn = norm(r_this);
    theta = acos(r_this(3) / rn);
    phi = atan2(r_this(2), r_this(1));
    sint = sin(theta);
    sinp = sin(phi);
    cost = cos(theta);
    cosp = cos(phi);
    vs = vsh_modified_in(theta, phi, l, m)' / rn^(l + 2);
    V(:, j) = [
        vs(1) * sint * cosp + vs(2) * cost * cosp - vs(3) * sinp;
        vs(1) * sint * sinp + vs(2) * cost * sinp + vs(3) * cosp;
        vs(1) * cost - vs(2) * sint;
    ];
    out.r_this(:, j) = r_this;
    out.theta(1, j) = theta;
    out.phi(1, j) = phi;
    out.vs(:, j) = vs;
    out.V(:, j) = V(:, j);
end
out.weights = weights;
out.weighted = V * weights;
out.element = dot(V * weights, EZ);
out.scaled_element = -mu0 * out.element * 100;

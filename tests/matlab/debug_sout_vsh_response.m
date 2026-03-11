function out = debug_sout_vsh_response(r_sphere, R, EX, EY, EZ, l, m)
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
    ws = vsh_modified_out(theta, phi, l, m)' * rn^(l - 1);
    W(:, j) = [
        ws(1) * sint * cosp + ws(2) * cost * cosp - ws(3) * sinp;
        ws(1) * sint * sinp + ws(2) * cost * sinp + ws(3) * cosp;
        ws(1) * cost - ws(2) * sint;
    ];
    out.r_this(:, j) = r_this;
    out.theta(1, j) = theta;
    out.phi(1, j) = phi;
    out.ws(:, j) = ws;
    out.W(:, j) = W(:, j);
end
out.weights = weights;
out.weighted = W * weights;
out.element = dot(W * weights, EZ);
out.scaled_element = -mu0 * out.element * 100;

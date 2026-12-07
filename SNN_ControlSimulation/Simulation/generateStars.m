function [stars, star_intensity, star_sizes, star_colors] = generateStars(num_stars, min_dist, max_dist)
%GENERATESTARS Generate uniformly distributed synthetic stars on a celestial sphere.
%   Returns [num_stars x 3] Cartesian positions and random intensities in [0.2, 1.0].

    % Uniform Right Ascension in [0, 2*pi]
    RA = 2 * pi * rand(num_stars, 1);

    % Uniform Declination on the sphere via arcsin to avoid polar clustering
    sin_Dec = 2 * rand(num_stars, 1) - 1;
    Dec = asin(sin_Dec);

    % Fixed celestial sphere radius
    star_r = 1000;

    % Convert spherical (RA, Dec, r) to Cartesian (x, y, z)
    star_x = star_r .* cos(Dec) .* cos(RA);
    star_y = star_r .* cos(Dec) .* sin(RA);
    star_z = star_r .* sin(Dec);

    stars = [star_x, star_y, star_z];

    % Assign random relative star intensity in [0.2, 1.0]
    star_intensity = 0.2 + 0.8 * rand(num_stars, 1);
end

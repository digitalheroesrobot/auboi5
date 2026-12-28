   // AUBO electrostatic spray nozzle
    // All dimensions in millimetres
    //
    // Mounting plane: Z = 0
    // Rear end:       Z = -110
    // Spray output:   Z = +200
    // Total length:   310 mm
    // Output diameter: 20 mm

    $fn = 80;

    module tapered_body(z, length, d1, d2) {
        translate([0, 0, z])
            cylinder(h=length, d1=d1, d2=d2);
    }

    module spray_gun() {
        union() {

            // Rear end cap: -110 to -100 mm
            tapered_body(-110, 10, 32, 36);

            // Main rear housing: -100 to +165 mm
            tapered_body(-100, 265, 36, 28);

            // Mounting collar centred at Z = 0
            translate([0, 0, -5])
                cylinder(h=10, d=48);

            // Front nozzle housing: +165 to +185 mm
            tapered_body(165, 20, 28, 20);

            // Output section: +185 to +200 mm
            translate([0, 0, 185])
                cylinder(h=15, d=20);

            // Side electrical connector
            translate([14, 0, 65])
                rotate([0, 90, 0])
                    cylinder(h=16, d=12);

            // Small side control housing
            translate([-15, -12, 65])
                cube([10, 24, 40]);

            // Top indicator
            translate([0, 0, 95])
                cylinder(h=8, d=12);
        }
    }

    spray_gun();


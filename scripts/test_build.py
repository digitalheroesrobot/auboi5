"""Offline regression tests for generated Colcon artifact migration."""
import pathlib
import subprocess
import tempfile
import unittest


class BuildMigrationTests(unittest.TestCase):
    def run_case(self, mode):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root/"scripts").mkdir()
            (root/"fake_ros.sh").write_text(
                'python3() { :; }\ncolcon() { printf "%s\\n" "$@" > colcon-args.txt; }\n')
            original = pathlib.Path(__file__).with_name("build.sh").read_text()
            (root/"scripts/build.sh").write_text(original.replace(
                "source /opt/ros/humble/setup.bash", 'source "$PWD/fake_ros.sh"'))
            pkg="auboi5_painting_moveit"
            build=root/"build"/pkg
            stage=build/"ament_cmake_python"/pkg/pkg
            stage.parent.mkdir(parents=True)
            install=root/"install"/pkg
            install.mkdir(parents=True)
            (root/"install/.colcon_install_layout").write_text("merged" if mode=="merged" else "isolated")
            (root/"build/aubo_description").mkdir()
            (root/"install/aubo_description").mkdir()
            (install/"preserve.txt").write_text("generated")
            if mode=="copy":
                stage.mkdir()
            elif mode=="cache":
                (build/"CMakeCache.txt").write_text("AMENT_CMAKE_SYMLINK_INSTALL:BOOL=OFF\n")
            else:
                stage.symlink_to(root/"model-source")
            result=subprocess.run(["bash",str(root/"scripts/build.sh")],cwd=root,capture_output=True,text=True)
            self.assertEqual(result.returncode,1 if mode=="merged" else 0,result.stderr)
            backups=list(root.glob(".aubo-build-backup.*"))
            self.assertTrue((root/"build/aubo_description").is_dir())
            self.assertTrue((root/"install/aubo_description").is_dir())
            if mode in ("copy","cache"):
                self.assertEqual(len(backups),1)
                self.assertTrue((backups[0]/f"build-{pkg}").is_dir())
                self.assertEqual((backups[0]/f"install-{pkg}/preserve.txt").read_text(),"generated")
                self.assertFalse(build.exists())
            else:
                self.assertFalse(backups)
                self.assertTrue(install.is_dir())
            if mode!="merged":
                args=(root/"colcon-args.txt").read_text().splitlines()
                self.assertIn("--symlink-install",args)
                self.assertIn("--cmake-clean-cache",args)
            else:
                self.assertFalse((root/"colcon-args.txt").exists())

    def test_copied_python_directory(self): self.run_case("copy")
    def test_old_cache(self): self.run_case("cache")
    def test_existing_symlink(self): self.run_case("symlink")
    def test_merged_install_preserved(self): self.run_case("merged")


if __name__=="__main__":unittest.main()

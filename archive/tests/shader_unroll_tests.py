"""Semantic checks for the build-time GLSL integer-loop expander.

The supported loop subset is also valid C++; compare the original and expanded
programs across branches and bounds, independently of GPU compiler optimizations.
Run: python3 fidgets/tests/shader_unroll_tests.py
"""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from shader_unroll import unroll


class ShaderUnrollTests(unittest.TestCase):
    def test_control_flow_and_arithmetic_order(self):
        compiler = shutil.which('c++')
        self.assertIsNotNone(compiler, 'C++ compiler required for semantic check')
        body = '''
        int result=0;
        if(enabled) for(int k=0;k<4;++k) result=result*3+k+1;
        else for(int k=3;k>=0;--k) result=result*3+k+1;
        for(int row=0;row<6;++row) for(int col=0;col<=row;++col) {
            int temporary=row*7+col;
            result+=temporary;
        }
        for(int row=5;row>=0;--row) {
            for(int col=row+1;col<6;++col) result-=row+col;
        }
        if(enabled) for(uint k=0u;k<3u;++k) if(k==2u) return result+200;
        for(int k=0;k<count;++k) {
            for(uint j=0u;j<3u;++j) result+=k*2+int(j);
        }
        for(int empty=0;empty<0;++empty) result=-10000;
        return result;
        '''
        code = ('using uint=unsigned;\nint original(bool enabled,int count){' + body +
                '}\nint expanded(bool enabled,int count){' + unroll(body) +
                '}\nint main(){for(int n=0;n<12;++n)for(int flag=0;flag<2;++flag)'
                'if(original(flag,n)!=expanded(flag,n))return 1;return 0;}\n')
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'check.cpp'
            executable = Path(directory) / 'check'
            source.write_text(code)
            subprocess.run([compiler, '-std=c++17', '-O0', str(source), '-o', str(executable)], check=True)
            subprocess.run([str(executable)], check=True)

    def test_unexpected_size_is_rejected(self):
        with self.assertRaises(ValueError):
            unroll('for(int k=0;k<100;++k) value+=k;')

    def test_runtime_loops_are_retained(self):
        source = 'for(uint k=begin;k<end;++k) value+=k;'
        self.assertEqual(unroll(source), source)


if __name__ == '__main__':
    unittest.main()

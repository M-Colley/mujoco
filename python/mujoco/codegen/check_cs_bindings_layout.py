# Copyright 2026 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Checks that the C# bindings have the same memory layout as the C headers.

The Unity plug-in reads and writes MuJoCo structs through pointers such as
mjModel_* and mjData_*. A field whose C# offset differs from its C offset
therefore reads or writes the wrong memory without any error.

For every struct that generate_cs_bindings.py emits, this script prints the
struct size and the offset of every field twice: once from a C program that
is compiled against include/, and once from a C# program that is compiled
together with unity/Runtime/Bindings/MjBindings.cs. The C# offsets are taken
from pointers, which is the layout that unsafe code sees. Neither program
loads the MuJoCo library, and the check needs no Unity installation.

Requirements: a C compiler (cc, or cl in a Visual Studio prompt) and the
.NET SDK (dotnet).

Usage:
  python check_cs_bindings_layout.py [--include DIR] [--bindings FILE]
"""

import argparse
import itertools
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

_MUJOCO_PY = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_MUJOCO_PY))

# pylint: disable=g-import-not-at-top,protected-access
from codegen import generate_cs_bindings as gen
from introspect import ast_nodes
from introspect import structs as introspect_structs

_REPO = _MUJOCO_PY.parents[1]
_SIZE_KEY = 'sizeof'

_CSPROJ = """<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net$(NETCoreAppMaximumVersion)</TargetFramework>
    <LangVersion>9.0</LangVersion>
    <AllowUnsafeBlocks>true</AllowUnsafeBlocks>
    <Nullable>disable</Nullable>
    <ImplicitUsings>disable</ImplicitUsings>
    <EnableDefaultCompileItems>false</EnableDefaultCompileItems>
    <NoWarn>CS8981;CS0169;CS0649</NoWarn>
  </PropertyGroup>
  <ItemGroup>
    <Compile Include="Program.cs" />
    <Compile Include="{bindings}" />
  </ItemGroup>
</Project>
"""


def _array_cs_type(inner):
  """Returns the C# element type that the generator uses for an array."""
  if isinstance(inner, ast_nodes.ValueType):
    return gen._resolve_type_name(inner.name)
  if isinstance(inner, ast_nodes.PointerType):
    return gen._resolve_cs_type(inner)
  return 'int'


def _probes(fields, known_structs, c_prefix='', cs_prefix=''):
  """Yields (C designator, C# member path, is fixed buffer) for every field.

  The C# names follow the rules in generate_cs_bindings.py: reserved words
  get a trailing underscore, members of anonymous unions and structs are
  flattened into the parent, and arrays of structs become one member per
  element (name0, name1 or name0_1).

  Args:
    fields: Fields of a StructDecl or of an anonymous struct or union.
    known_structs: C# names of all generated structs.
    c_prefix: C member designator of the enclosing field.
    cs_prefix: C# member path of the enclosing field.
  """
  for field in fields:
    if isinstance(
        field, (ast_nodes.AnonymousUnionDecl, ast_nodes.AnonymousStructDecl)
    ):
      yield from _probes(field.fields, known_structs, c_prefix, cs_prefix)
      continue
    c_name = c_prefix + field.name
    cs_name = cs_prefix + gen._mangle_name(field.name)
    field_type = field.type
    if field.array_extent is not None or isinstance(
        field_type, (ast_nodes.ValueType, ast_nodes.PointerType)
    ):
      yield c_name, cs_name, False
    elif isinstance(
        field_type,
        (ast_nodes.AnonymousStructDecl, ast_nodes.AnonymousUnionDecl),
    ):
      yield c_name, cs_name, False
      yield from _probes(
          field_type.fields, known_structs, c_name + '.', cs_name + '.'
      )
    elif isinstance(field_type, ast_nodes.ArrayType):
      cs_type = _array_cs_type(field_type.inner_type)
      expanded = cs_type not in gen._ALLOWED_FIXED_ARRAYS and (
          cs_type in known_structs or cs_type in gen._BLITTABLE_TYPES
      )
      if not expanded:
        yield c_name, cs_name, True
        continue
      for index in itertools.product(*(range(n) for n in field_type.extents)):
        yield (
            c_name + ''.join(f'[{i}]' for i in index),
            cs_name + '_'.join(str(i) for i in index),
            False,
        )
    else:
      raise TypeError(f'unhandled field {c_name}: {field_type}')


def _collect():
  """Returns [(C# struct name, C struct name, probes)] for all structs."""
  selected = [
      (name, decl)
      for name, decl in introspect_structs.STRUCTS.items()
      if not gen._is_omitted_struct(name)
  ]
  known_structs = {gen._get_struct_typename(decl) for _, decl in selected}
  for _, decl in selected:
    for field in decl.fields:
      if isinstance(field, ast_nodes.StructFieldDecl) and isinstance(
          field.type,
          (ast_nodes.AnonymousStructDecl, ast_nodes.AnonymousUnionDecl),
      ):
        known_structs.add(field.name)
  return [
      (
          gen._get_struct_typename(decl),
          decl.declname,
          list(_probes(decl.fields, known_structs)),
      )
      for _, decl in selected
  ]


def _c_source(structs):
  lines = [
      '#include <stddef.h>',
      '#include <stdio.h>',
      '#include <mujoco/mujoco.h>',
      'int main(void) {',
  ]
  for cs_struct, c_struct, probes in structs:
    lines.append(
        f'  printf("{cs_struct}\\t{_SIZE_KEY}\\t%zu\\n", sizeof({c_struct}));'
    )
    for c_name, _, _ in probes:
      lines.append(
          f'  printf("{cs_struct}\\t{c_name}\\t%zu\\n",'
          f' offsetof({c_struct}, {c_name}));'
      )
  lines += ['  return 0;', '}', '']
  return '\n'.join(lines)


def _cs_source(structs):
  lines = [
      'using System;',
      'using System.Runtime.InteropServices;',
      'using static Mujoco.MujocoLib;',
      'unsafe static class Program {',
      (
          '  static void P(string s, string f, long v) =>'
          ' Console.WriteLine(s + "\\t" + f + "\\t" + v);'
      ),
  ]
  calls = []
  for i, (cs_struct, _, probes) in enumerate(structs):
    calls.append(f'    S{i}();')
    lines += [
        f'  static void S{i}() {{',
        (
            f'    var p = ({cs_struct}*)NativeMemory.AllocZeroed('
            f'(nuint)sizeof({cs_struct}));'
        ),
        '    var b = (byte*)p;',
        f'    P("{cs_struct}", "{_SIZE_KEY}", sizeof({cs_struct}));',
    ]
    for c_name, cs_name, is_fixed in probes:
      address = f'p->{cs_name}' if is_fixed else f'&p->{cs_name}'
      lines.append(f'    P("{cs_struct}", "{c_name}", (byte*){address} - b);')
    lines += ['    NativeMemory.Free(p);', '  }']
  lines += ['  static void Main() {'] + calls + ['  }', '}', '']
  return '\n'.join(lines)


def _run(cmd, cwd):
  result = subprocess.run(
      cmd, cwd=cwd, capture_output=True, text=True, check=False
  )
  if result.returncode != 0:
    sys.exit(
        f'command failed: {" ".join(map(str, cmd))}\n'
        f'{result.stdout[-4000:]}\n{result.stderr[-4000:]}'
    )
  return result.stdout


def _parse(text):
  table = {}
  for line in text.splitlines():
    struct, key, value = line.split('\t')
    table[(struct, key)] = int(value)
  return table


def _c_layout(structs, include, cc, work):
  src = work / 'layout.c'
  src.write_text(_c_source(structs))
  exe = work / ('layout_c.exe' if os.name == 'nt' else 'layout_c')
  if pathlib.Path(cc).stem.lower() == 'cl':
    cmd = [
        cc,
        '/nologo',
        f'/I{include}',
        str(src),
        f'/Fe{exe}',
        f'/Fo{work / "layout.obj"}',
    ]
  else:
    cmd = [cc, '-std=c11', f'-I{include}', str(src), '-o', str(exe)]
  _run(cmd, work)
  return _parse(_run([str(exe)], work))


def _cs_layout(structs, bindings, dotnet, work):
  proj = work / 'cs'
  proj.mkdir()
  (proj / 'Program.cs').write_text(_cs_source(structs))
  (proj / 'Layout.csproj').write_text(_CSPROJ.format(bindings=bindings))
  _run(
      [dotnet, 'build', '-c', 'Release', '-o', 'out', '-nologo', '-v', 'q'],
      proj,
  )
  return _parse(_run([dotnet, str(proj / 'out' / 'Layout.dll')], proj))


def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('--include', default=_REPO / 'include', type=pathlib.Path)
  parser.add_argument(
      '--bindings',
      default=_REPO / 'unity' / 'Runtime' / 'Bindings' / 'MjBindings.cs',
      type=pathlib.Path,
  )
  parser.add_argument('--cc', default='cl' if os.name == 'nt' else 'cc')
  parser.add_argument('--dotnet', default='dotnet')
  parser.add_argument(
      '--all', action='store_true', help='list every mismatching field'
  )
  args = parser.parse_args()
  for tool in (args.cc, args.dotnet):
    if shutil.which(tool) is None:
      sys.exit(f'{tool} not found')

  structs = _collect()
  with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp)
    c = _c_layout(structs, args.include.resolve(), args.cc, work)
    cs = _cs_layout(structs, args.bindings.resolve(), args.dotnet, work)

  bad_structs = 0
  for cs_struct, _, probes in structs:
    keys = [_SIZE_KEY] + [c_name for c_name, _, _ in probes]
    diffs = [k for k in keys if c[(cs_struct, k)] != cs[(cs_struct, k)]]
    if not diffs:
      continue
    bad_structs += 1
    print(f'{cs_struct}: {len(diffs)} of {len(keys)} values differ')
    for key in diffs if args.all else diffs[:3]:
      print(f'  {key}: C {c[(cs_struct, key)]}, C# {cs[(cs_struct, key)]}')
  checked = sum(len(p) + 1 for _, _, p in structs)
  print(
      f'{len(structs)} structs, {checked} values checked,'
      f' {bad_structs} structs differ'
  )
  return 1 if bad_structs else 0


if __name__ == '__main__':
  sys.exit(main())

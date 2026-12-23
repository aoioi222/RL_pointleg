const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync, existsSync } = require('node:fs');
const { resolve } = require('node:path');
const vm = require('node:vm');

const root = resolve(__dirname, '../..');
const html = readFileSync(resolve(root, 'tools/训练命令生成器.html'), 'utf8');
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const { build, defaults, tasks, targets, experiment, taskId, checkItems, toolItems, legacyItems } =
  vm.runInNewContext(source + '\n;({build, defaults, tasks, targets, experiment, taskId, checkItems, toolItems, legacyItems})');
const flat = 'D:\\训练 数据\\pointleg_flat\\run[1](a)+.x\\model_10.pt';
const stones = "E:\\logs\\pointleg_stepping_stones\\o'neil+ [a] $(test)\\model_900.pt";
const page = (key, params) => build(key, { ...defaults, ...params }, root);

function command(key, params) {
  const { parts, errors } = page(key, params);
  assert.equal(errors.length, 0, JSON.stringify({ key, params, errors }));
  const text = parts.join(' ');
  assert.ok(text.length);
  assert.doesNotMatch(text, /undefined|NaN|PointLeg--v0/);
  const script = text.match(/\.\\[\w\\]+\.py\b/);
  if (script) assert.ok(existsSync(resolve(root, ...script[0].split('\\'))), script[0]);
  return text;
}

function rejected(key, params) {
  assert.ok(page(key, params).errors.length, JSON.stringify({ key, params }));
}

test('页面任务与启用的 TaskSpec 一致，迁移只列出已配置目标', () => {
  const registry = readFileSync(resolve(root, 'src/pointleg/__init__.py'), 'utf8');
  const registered = [...registry.matchAll(/"(PointLeg-[\w-]+)":\s*TaskSpec\(([\s\S]*?)\n\s*\),/g)]
    .filter(([, , args]) => !/enabled\s*=\s*False/.test(args)).map(([, id]) => id);
  assert.deepEqual(Object.keys(tasks).map(taskId).sort(), registered.sort());
  for (const task of Object.keys(tasks)) {
    const path = 'logs/rsl_rl/' + experiment(task) + '/trial.1/model_100.pt';
    const fresh = command('train', { task });
    for (const trainMode of ['new', 'resume', 'debug']) {
      const params = { task, trainMode, path: trainMode === 'resume' ? path : '' };
      const regular = command('train', params);
      assert.doesNotMatch(regular, /--competition|--hardness_final/);
      const highest = command('train', { ...params, trainHighest: true });
      assert.match(highest, /--hardness_final True/);
      assert.equal(highest.replace(' --hardness_final True', ''), regular);
    }
    assert.ok(fresh.includes(taskId(task)));
    assert.ok(fresh.includes('--env.scene.num-envs ' + (task === 'TireArray' ? 32 : 512)));
    const resume = command('train', { task, path, trainMode: 'resume' });
    assert.ok(resume.includes("--log-root 'logs\\rsl_rl'"));
    assert.ok(resume.includes("--agent.load-run '^trial\\.1$'"));
    for (const viewer of ['native', 'viser']) {
      for (const playEnvs of ['1', '4']) {
        const params = { task, path, viewer, playEnvs };
        const regular = command('play', params);
        assert.ok(regular.includes('--num-envs ' + playEnvs + ' --viewer ' + viewer));
        assert.doesNotMatch(regular, /--hardness_final|--competition/);
        const final = command('play', { ...params, hardnessFinal: true });
        assert.equal(final.replace(' --hardness_final True', ''), regular);
        assert.match(final, /--hardness_final True/);
      }
    }
    assert.match(command('export', { task, path }), /model_100\.onnx/);
    if (targets.includes(task)) assert.ok(command('transfer', { transferTask: task, path: flat }).includes(taskId(task)));
    else rejected('transfer', { transferTask: task, path: flat });
  }
});

test('续训精确匹配运行名和模型，处理引号、UNC、共用目录和任务冲突', () => {
  const params = { trainMode: 'resume', path: stones, trainHighest: true, hardnessFinal: true };
  const text = command('train', params);
  assert.ok(text.includes("--agent.load-run '^o''neil\\+ \\[a\\] \\$\\(test\\)$'"));
  assert.ok(text.includes("--agent.load-checkpoint '^model_900\\.pt$'"));
  const quick = page('train', params).links.filter(item => item.command?.includes('pointleg play'));
  assert.equal(quick.length, 4);
  assert.match(text, /--hardness_final True/);
  assert.doesNotMatch(text, /--competition/);
  for (const item of quick) assert.match(item.command, /--hardness_final True --num-envs [14] --viewer (native|viser)/);
  assert.ok(command('train', { ...params, path: '"//server/share/pointleg_flat/foo/model.pt"' }).includes("--log-root '\\\\server\\share'"));
  const rough = flat.replace('flat', 'rough');
  rejected('train', { ...params, path: rough });
  assert.match(command('train', { ...params, path: rough, task: 'RoughMixed' }), /PointLeg-RoughMixed-v0/);
  rejected('train', { ...params, task: 'Flat' });
  rejected('train', { ...params, path: 'D:\\model.pt' });
  rejected('train', { ...params, path: 'D:\\pointleg_flat\\..\\model.pt' });
});

test('训练、回放与任务专项评估选项不混用', () => {
  assert.match(command('train', { task: 'SteppingStones', trainMode: 'debug', trainHighest: true }), /--debug --hardness_final True/);
  const trainOnly = page('train', { path: stones, trainMode: 'resume', trainHighest: true });
  for (const item of trainOnly.links) assert.doesNotMatch(item.command || '', /--hardness_final/);
  const params = { trainMode: 'resume', path: flat, hardnessFinal: true };
  assert.doesNotMatch(command('train', params), /--hardness_final/);
  const quick = page('train', params).links.filter(item => item.command?.includes('pointleg play'));
  assert.equal(quick.length, 4);
  for (const item of quick) assert.match(item.command, /--hardness_final True/);
  for (const agent of ['zero', 'random']) {
    const play = command('play', { task: 'Slope', agent, hardnessFinal: true });
    assert.match(play, /--hardness_final True/);
    assert.ok(play.includes('--agent ' + agent));
    assert.doesNotMatch(play, /--checkpoint-file/);
  }
  assert.match(command('play', { agent: 'zero' }), /--agent zero/);
  assert.match(command('evaluate', { path: flat, task: 'Slope', targetWall: false }), /--no-include-target-wall/);
  rejected('evaluate', { path: stones });
  rejected('evaluate', { path: flat, task: 'Crawl' });
  for (const params of [{ iterations: '0' }, { envs: '-1' }, { seed: '1.5' }, { runName: 'CON' }, { saveInterval: '; id' }]) rejected('train', params);
  rejected('transfer', { path: flat, outputRun: '..' });
  rejected('board', { boardMode: 'all', port: '65536' });
});

test('Sim2Sim 的策略、场地、记录、时长与 S2 入口', () => {
  const text = command('sim', { path: stones, velocity: true, vx: '-0.3', trace: 'trace.csv', headless: true });
  for (const token of ['--scene', '--command -0.3 0 0', '--duration 20', '--stepping-trace']) assert.ok(text.includes(token));
  assert.match(command('sim', { path: flat.replace('.pt', '.onnx') }), /--with-requirements/);
  for (const simMode of ['multi', 'zero']) {
    const cmd = command('sim', { simMode, path: stones });
    assert.doesNotMatch(cmd, /--checkpoint/);
    assert.ok(cmd.includes(simMode === 'multi' ? '--task PointLeg-Flat-v0 --multi-policy' : '--check-model'));
  }
  for (const params of [{ headless: true, duration: '0' }, { delay: '3' }, { terrain: 'floor' }, { trace: 'bad.txt' }, { velocity: true, vx: '0; id' }]) rejected('sim', { path: stones, ...params });
  for (const s2Mode of ['s2', 'flow', 'manual']) assert.match(command('route', { s2Mode }), /sim2sim_all_work/);
  rejected('route', { s2Time: '181' });
});

test('融合版的梅花桩快捷回放、操作提示和 CPU 诊断与当前入口一致', () => {
  const entry = readFileSync(resolve(root, 'sim2sim_all_work/pointleg_sim2sim.py'), 'utf8');
  const slot6 = entry.match(/"6":\s*"(model_\d+\.pt)"/)[1];
  const latest = page('sim', { simMode: 'multi' }).links.find(item => item.label.startsWith('回放新版梅花桩'));
  assert.ok(latest);
  assert.ok(latest.patch.path.endsWith('\\' + slot6));
  assert.ok(existsSync(resolve(root, ...latest.patch.path.split('\\'))));
  const replay = command('sim', latest.patch);
  assert.match(replay, /--task PointLeg-SteppingStones-v0/);
  assert.match(replay, /--checkpoint .*model_\d+\.pt/);
  assert.match(replay, /--scene .*scene_terrain\.xml/);
  for (const view of [page('sim', { simMode: 'multi' }), page('route', { s2Mode: 'manual' })]) {
    assert.match(view.fields, /Ctrl\+F5/);
    assert.match(view.fields, /Ctrl\+4/);
    assert.match(view.fields, /Ctrl\+6/);
  }
  const diagnostic = command('check', { diagnostic: 'stone' });
  assert.match(diagnostic, /-m unittest -q pointleg\.tests\.test_stepping_exit_success/);
  assert.match(diagnostic, /pointleg\.tests\.test_stepping_swing_speed/);
  assert.doesNotMatch(diagnostic, /check_stepping_stones\.py/);
});

test('工具箱和诊断命令引用现有脚本', () => {
  for (const diagnostic of Object.keys(checkItems)) command('check', { diagnostic });
  for (const tool of Object.keys({ ...toolItems, ...legacyItems })) {
    command('tools', { tool, path: flat, dest: 'D:\\new.pt', pcd: 'D:\\old.pcd', pcdOut: 'D:\\new.pcd', wheelPolicy: 'D:\\wheel.onnx' });
  }
  rejected('tools', { tool: 'transform', pcd: 'D:\\old.pcd', pcdOut: 'D:\\.\\OLD.pcd' });
  rejected('tools', { tool: 'copy', path: flat, dest: flat });
});

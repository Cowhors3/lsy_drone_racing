# Lab commands

```bash
cd ~/repos/lsy_drone_racing && git fetch && git checkout Kevin_RL && git pull
```

```bash
python scripts/deploy.py --config level2.toml
```

```bash
E2E_POLICY=policy_l3h.npz python scripts/deploy.py --config level2.toml
```

```bash
E2E_POLICY=policy_l3h.npz python scripts/deploy.py --config level3.toml
```

```bash
E2E_POLICY=policy_l3q.npz python scripts/deploy.py --config level3.toml
```

```bash
E2E_POLICY=policy_v2h.npz python scripts/deploy.py --config level2.toml --controller xji_e2e_racer_v2.py
```

```bash
E2E_POLICY=policy_v2h.npz python scripts/deploy.py --config level3.toml --controller xji_e2e_racer_v2.py
```

```bash
E2E_POLICY=policy_v2i.npz python scripts/deploy.py --config level2.toml --controller xji_e2e_racer_v2.py
```

```bash
E2E_POLICY=policy_v2i.npz python scripts/deploy.py --config level3.toml --controller xji_e2e_racer_v2.py
```

```bash
E2E_POLICY=policy_v2g.npz python scripts/deploy.py --config level3.toml --controller xji_e2e_racer_v2.py
```

```bash
E2E_POLICY=policy_l3g.npz python scripts/deploy.py --config level3.toml
```

```bash
cd ~/repos/lsy_drone_racing && git add -f logs && git commit -m "Add lab flight logs 1223" && git push
```

```bash
git config user.name "Cowhors3"
git config user.email "Cowhors3@users.noreply.github.com"
git add -f logs
git commit -m "Add lab flight logs"
git push
```

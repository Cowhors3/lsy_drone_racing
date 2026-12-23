# Lab commands

```bash
cd ~/repos/lsy_drone_racing && git fetch && git checkout Kevin_RL && git pull
```

```bash
python scripts/deploy.py --config level2.toml
```

```bash
E2E_POLICY=policy_l3n.npz python scripts/deploy.py --config level2.toml
```

```bash
E2E_POLICY=policy_l3n.npz python scripts/deploy.py --config level3.toml
```

```bash
E2E_POLICY=policy_l3h.npz python scripts/deploy.py --config level2.toml
```

```bash
E2E_POLICY=policy_l3h.npz python scripts/deploy.py --config level3.toml
```

```bash
E2E_POLICY=policy_l3m.npz python scripts/deploy.py --config level3.toml
```

```bash
E2E_POLICY=policy_l3g.npz python scripts/deploy.py --config level3.toml
```

```bash
E2E_POLICY=policy_l3g.npz python scripts/deploy.py --config level2.toml
```

```bash
cd ~/repos/lsy_drone_racing && git add -f logs && git commit -m "Add lab flight logs 1209" && git push
```

```bash
git config user.name "Cowhors3"
git config user.email "Cowhors3@users.noreply.github.com"
git add -f logs
git commit -m "Add lab flight logs"
git push
```

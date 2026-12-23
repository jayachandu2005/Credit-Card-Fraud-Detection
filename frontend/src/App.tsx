import { Navigate, Route, Routes } from 'react-router-dom'
import {
  AssistantPage,
  AutoMLPage,
  Dashboard,
  DatasetPage,
  FraudPage,
  ReportsPage,
  Shell,
} from './WorkspaceApp'

export default function App() {
  return <Shell>
    <Routes>
      <Route path="/" element={<Dashboard/>}/>
      <Route path="/fraud" element={<FraudPage/>}/>
      <Route path="/datasets" element={<DatasetPage/>}/>
      <Route path="/automl" element={<AutoMLPage/>}/>
      <Route path="/assistant" element={<AssistantPage/>}/>
      <Route path="/reports" element={<ReportsPage/>}/>
      <Route path="*" element={<Navigate to="/" replace/>}/>
    </Routes>
  </Shell>
}
